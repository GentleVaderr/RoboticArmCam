<div align="center">

# Robot kolu için yörünge optimizasyonu

**Kolun ucu verilen noktalara, güvenli bölgeden çıkmadan ve az hareketle nasıl gider?**<br>
Dört yöntem aynı hedeflerde karşılaştırıldı. Bütün noktaları birlikte çözen SLSQP üç senaryoda da en iyi sonucu verdi.

![SciPy](https://img.shields.io/badge/SciPy-SLSQP%20%2B%20DE-89b4fa?style=flat-square&labelColor=181825)
![Robot](https://img.shields.io/badge/Robot-KUKA%20iiwa-fab387?style=flat-square&labelColor=181825)
![Problem](https://img.shields.io/badge/Problem-Do%C4%9Frusal%20olmayan-cba6f7?style=flat-square&labelColor=181825)

<img src="images/yorunge.gif" width="860" alt="30 noktalı senaryoda solda eşzamanlı SLSQP, sağda standart ters kinematik; standart yöntem uzak hedefte yarıçap sınırını aşıyor">

<sub>30 noktalı senaryo. Mavi noktalar normal, kırmızılar bilerek güvenli bölgenin dışına konmuş hedefler. Sağdaki yöntem uzak hedefe ulaşmak için sınırı aşıyor.</sub>

</div>

[RoboticArmCam](../README.md) bitirme projesinin üzerine, Optimizasyon dersi için yapılmış ayrı bir katmandır. Ana proje insan kolunu taklit eder; bu bölüm ise "ucu şu noktaya götür" sorusunu çözer. Ana projenin kodu değiştirilmedi, eklem sınırları oradaki `config.py` dosyasından alınır.

## Problem

Her hedef nokta için üç açı seçilir: omuz dönüşü, omuz kalkışı ve dirsek. 30 noktada bu 90 bilinmeyen demektir.

$$\min_{\theta_1,\dots,\theta_N}\ \sum_{k=1}^{N} \lVert p(\theta_k) - p_k^{*} \rVert^2 + \lambda \sum_{k=1}^{N} \lVert \theta_k - \theta_{k-1} \rVert^2$$

- **İlk terim** ucun hedefe uzaklığını, **ikinci terim** eklemlerin gereksiz hareketini cezalandırır. İkisinin dengesini λ = 0.02 kurar.
- **Yükseklik sınırı:** Uç en az 0.55 m yukarıda kalır, böylece masaya çarpmaz.
- **Yarıçap sınırı:** Uç tabandan yatayda en fazla 0.78 m uzaklaşır.
- **Eklem sınırları:** Dönüş -90° … 90°, kalkış 0° … 150°, dirsek 0° … 135°.

## Yöntemler

| Yöntem | Nasıl çalışır? |
|---|---|
| **Eşzamanlı SLSQP** | Bütün noktaları tek problemde, birlikte çözer |
| **Ardışık SLSQP** | Noktaları sırayla çözer, sonrakileri göremez |
| **Diferansiyel evrim (DE)** | Türev kullanmadan rastgele adaylarla arar, 30 kez çalıştırıldı |
| **Standart IK (DLS)** | Klasik ters kinematik; yükseklik ve yarıçap sınırını bilmez |

## Sonuçlar

`J` amaç fonksiyonunun değeridir, düşük olması iyidir. DE satırları 30 çalıştırmanın ortalamasıdır.

| Senaryo | Yöntem | J | Hata, RMSE (mm) | Toplam hareket (°) | Sınır aşımı (mm) | Süre (ms) |
|---|---|--:|--:|--:|--:|--:|
| **5 nokta** | **Eşzamanlı SLSQP** | **0.1082** | 62.57 | 381.4 | 0.00 | 28.0 |
| | Ardışık SLSQP | 0.1154 | 54.82 | 390.6 | 0.00 | 17.2 |
| | DE | 0.1154 | 54.81 | 390.6 | 0.07 | 62.3 |
| | Standart IK | 0.1453 | 43.04 | 458.3 | 49.93 | 13.1 |
| **15 nokta** | **Eşzamanlı SLSQP** | **0.3999** | 126.13 | 834.5 | 0.00 | 111.0 |
| | Ardışık SLSQP | 0.4121 | 126.12 | 846.1 | 0.00 | 52.5 |
| | DE | 0.4121 | 126.12 | 846.1 | 0.07 | 179.7 |
| | Standart IK | 1.1784 | 246.19 | 1037.1 | 0.00 | 22.0 |
| **30 nokta** | **Eşzamanlı SLSQP** | **0.2899** | 41.13 | 1287.1 | 0.00 | 331.4 |
| | Ardışık SLSQP | 0.8967 | 142.33 | 1297.8 | 0.00 | 97.6 |
| | DE | 0.3854 | 49.51 | 1338.2 | 0.07 | 358.9 |
| | Standart IK | 0.3937 | 30.44 | 1478.7 | 49.92 | 29.6 |

- **Düşük hata tek başına yetmez.** Standart IK iki senaryoda hedefe daha yakın görünüyor, ama bunu yarıçap sınırını yaklaşık 50 mm aşarak yapıyor.
- **İleriyi görmek fark yaratıyor.** 30 noktada ardışık çözüm kötü bir duruşa takıldı ve J değeri eşzamanlı çözümün yaklaşık üç katına çıktı.
- **Bedeli süre.** Eşzamanlı çözüm, nokta sayısı arttıkça belirgin biçimde yavaşlıyor.

![Dört yöntemin hata, hareket ve süre karşılaştırması](figures/02_yontem_karsilastirma_hata_sure.png)

> [!NOTE]
> Bazı hedefler bilerek ulaşılamayacak yerlere kondu. Bu yüzden hata değerleri robotun genel hassasiyeti olarak okunmamalı.

## Çalıştırma

Ana projenin [kurulumunu](../README.md#kurulum) `feature/optimization` dalında yaptıktan sonra, projenin kök klasöründe:

```powershell
git switch feature/optimization
pip install scipy matplotlib pandas
python optimization_homework/run_all.py
```

Bütün deneyleri çalıştırıp `results/` ve `figures/` klasörlerini yeniler. Geliştirme bilgisayarında yaklaşık 30 saniye sürdü.

Bir çözümü 3B simülasyonda izlemek için:

```powershell
python optimization_homework/replay_pybullet.py --scale buyuk --method SLSQP_Eszamanli
```

`--scale` için `kucuk`, `orta`, `buyuk`; `--method` için `SLSQP_Eszamanli`, `SLSQP_Ardisik`, `Standart_IK`, `DE_Stokastik_EnIyi` kullanılabilir.

## Ayrıntılar

<details>
<summary><b>Yörüngeler ve eklem açıları</b></summary>

15 noktalı senaryo. Standart IK, 13 numaralı hedefte omuz dönüşünü sınıra dayayıp 866 mm hata yapıyor.

![15 noktalı senaryoda uç yörüngeleri ve eklem açıları](figures/04_3b_yorunge_ve_eklemler.png)

</details>

<details>
<summary><b>Ayarlar değişince ne oluyor?</b></summary>

λ değerinin etkisi:

![Lambda duyarlılığı](figures/05_duyarlilik_lambda.png)

Eklem sınırlarını daraltmanın etkisi:

![Eklem sınırı duyarlılığı](figures/06_duyarlilik_limit_daraltma.png)

Nokta sayısının etkisi:

![Nokta sayısı duyarlılığı](figures/07_duyarlilik_nokta_sayisi.png)

</details>

<details>
<summary><b>Sonuçlara ne kadar güvenilir?</b></summary>

- Çözümler yerel optimum koşullarını (KKT) sayısal tolerans içinde sağlıyor.
- 30 farklı başlangıçla yapılan denemelerde anlamlı ölçüde daha iyi bir çözüm çıkmadı. Problem konveks olmadığı için bu, mutlak en iyinin bulunduğunu **kanıtlamaz**.
- Hedefler yapaydır, gerçek kamera kaydı kullanılmadı.
- Model yalnızca geometriyi hesaba katar; kütle, motor torku ve hız sınırı yoktur.
- Sınırlar yalnızca hedef noktalarında ve kolun ucunda denetlenir. Gerçek bir robotta ara hareketin ve dirseğin de denetlenmesi gerekir.

Bu testi tekrarlamak için: `python optimization_homework/kkt_multistart_check.py`

</details>

<details>
<summary><b>Klasör yapısı</b></summary>

```text
├── run_all.py                 Bütün deneyleri çalıştırır
├── robot_model.py             Kolun geometrisi, PyBullet ile karşılaştırma
├── nlp_model.py               Amaç fonksiyonu, sınırlar ve senaryolar
├── solvers.py                 Dört çözüm yöntemi
├── run_experiments.py         Karşılaştırma deneyleri
├── sensitivity_analysis.py    Ayarların etkisi
├── math_verification_2dof.py  İki eklemli küçük örneğin adım adım çözümü
├── kkt_multistart_check.py    KKT ve 30 başlangıç testi
├── visualize.py               Grafikler
├── replay_pybullet.py         Çözümü 3B izleme
├── results/                   Sayısal sonuçlar (CSV)
└── figures/                   Grafikler
```

</details>

---

<div align="center"><sub><b>Ahmet Furkan Aktaş</b> · Optimizasyon dersi projesi</sub></div>

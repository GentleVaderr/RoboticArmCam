<div align="center">

# RoboticArmCam

**Kameraya kolunu göster, robot kol aynısını yapsın.**<br>
Sağ kolunuzu kameradan 3B olarak takip eder ve simülasyondaki 7 eklemli KUKA iiwa robotuna gerçek zamanlı aktarır.

![Python](https://img.shields.io/badge/Python-3.10%2B-89b4fa?style=flat-square&labelColor=181825)
![MediaPipe](https://img.shields.io/badge/MediaPipe-Pose%20%2B%20Hands-a6e3a1?style=flat-square&labelColor=181825)
![PyBullet](https://img.shields.io/badge/PyBullet-KUKA%20iiwa-fab387?style=flat-square&labelColor=181825)

<img src="docs/images/demo.gif" width="860" alt="Solda takip edilen kol ve açı paneli, sağda aynı hareketi yapan KUKA iiwa robotu">

<sub>Görüntü projenin kendi filtresi, bilgi paneli ve robot sürücüsüyle üretildi. Kamera yerine yapay bir iskelet kullanıldı.</sub>

</div>

Bilgisayar Mühendisliği bitirme projesidir. Robot şu anda simülasyonda çalışır; fiziksel kol için Raspberry Pi sürücüsünün taslağı hazırdır.

## Neler yapar?

- **Kolu 3B takip eder.** Omuzun yatay dönüşünü, omuzun kalkışını ve dirseğin bükülmesini hesaplar.
- **Eli tutucuya çevirir.** Başparmak ile işaret parmağının arası tutucunun açıklığını belirler. Ölçü avuç içine oranlandığı için kameraya uzaklığınız sonucu az etkiler.
- **Titremeyi azaltır.** Açılar yumuşatılır, çok küçük değişimler yok sayılır ve her eklem güvenli sınırları içinde tutulur.
- **Kol kaybolunca durur.** Kol veya el görüntüden çıkarsa robot son güvenli açısında bekler.
- **Omuz sıçramasını önler.** Kol aşağı sarkarken yatay dönüş güvenilir ölçülemez, bu yüzden son değer korunur.

## Nasıl çalışır?

```mermaid
flowchart LR
    K[Kamera] --> V["Kol ve el takibi<br>vision_tracker.py"]
    V --> F["Açı hesabı ve filtre<br>kinematics_filter.py"]
    F --> D{"Sürücü<br>drivers/"}
    D --> S["PyBullet simülasyonu"]
    D --> R["Raspberry Pi + PCA9685<br>(taslak)"]
```

`main.py` hangi robotun bağlı olduğunu bilmez, yalnızca ortak sürücü arayüzüyle konuşur. Simülasyondan gerçek kola geçmek için ana kodu değiştirmek gerekmez.

## Kurulum

Kamera ve Python 3.10 veya üzeri gerekir.

```powershell
git clone https://github.com/GentleVaderr/RoboticArmCam.git
cd RoboticArmCam
py -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python main.py
```

Linux ve macOS'ta sanal ortamı `python3 -m venv .venv` ile kurup `source .venv/bin/activate` ile açın.

> [!NOTE]
> Windows'ta PyBullet kurulurken derleme hatası alırsanız Python 3.10 veya 3.11 kullanın ya da *Microsoft C++ Build Tools* kurun.

## Kullanım

Kameranın karşısına, sağ kolunuz ve omzunuz görünecek şekilde geçin.

| Tuş | İşlev |
|---|---|
| `Q` veya `Esc` | Programı kapatır |
| `R` | Robotu güvenli başlangıç duruşuna döndürür |

Tuşlar kamera penceresi seçiliyken çalışır.

## Ayrıntılar

<details>
<summary><b>Açı sınırları ve robota aktarım</b></summary>

| Hareket | Aralık | KUKA eklemi | Dönüşüm |
|---|---|---|---|
| Omuz yatay dönüşü | -90° … 90° | 1 | `-açı` |
| Omuz kalkışı | 0° … 150° | 2 | `110 - 0.75 × açı` |
| Dirsek bükülmesi | 0° … 135° | 4 | `0.85 × açı` |
| Tutucu | 0° … 90° | yok | Uçta çizilen renkli çeneler |

KUKA modelinde parmak bulunmadığı için tutucu yalnızca görsel olarak gösterilir. Diğer dört eklem sabit durur.

</details>

<details>
<summary><b>Sık değiştirilen ayarlar (config.py)</b></summary>

| Ayar | Varsayılan | Ne işe yarar? |
|---|---|---|
| `TRACKED_ARM` | `"RIGHT"` | Takip edilecek kol, `"LEFT"` da olabilir |
| `CAMERA_INDEX` | `0` | Birden fazla kamera varsa hangisinin açılacağı |
| `EMA_ALPHA` | `0.25` | Küçüldükçe hareket yumuşar ama gecikme artar |
| `DEADBAND_DEGREES` | `1.5` | Bu değerin altındaki açı değişimleri yok sayılır |

Robot ters yöne dönüyorsa `PYBULLET_CONFIG` içindeki ilgili eklemin `direction` değerinin işaretini değiştirin.

</details>

<details>
<summary><b>Raspberry Pi ile gerçek kola geçiş</b></summary>

Bu sürücü henüz gerçek donanımda denenmedi. Donanım yoksa servo açılarını yalnızca ekrana yazar.

1. Raspberry Pi'de I2C'yi açın: `sudo raspi-config` → Interface Options → I2C.
2. `pip install adafruit-circuitpython-servokit adafruit-blinka` komutunu çalıştırın.
3. `config.py` içindeki `RPI_CONFIG` bölümünde servo kanallarını ve sınırlarını kendi kolunuza göre ayarlayın.
4. `python main.py --mode hardware` ile başlatın.

</details>

<details>
<summary><b>Klasör yapısı</b></summary>

```text
├── main.py                  Ana döngü ve bilgi paneli
├── config.py                Bütün ayarlar
├── vision_tracker.py        Kamera ve MediaPipe takibi
├── kinematics_filter.py     Açı hesabı, yumuşatma ve sınırlar
├── drivers/
│   ├── base_driver.py       Ortak sürücü arayüzü
│   ├── pybullet_driver.py   KUKA iiwa simülasyonu
│   └── rpi_driver.py        Raspberry Pi + PCA9685 taslağı
├── models/                  MediaPipe model dosyaları
└── optimization_homework/   Yörünge optimizasyonu çalışması
```

</details>

## Optimizasyon çalışması

[`optimization_homework`](optimization_homework/README.md) klasöründe aynı robot için farklı bir soru çözülür: kolun ucu verilen noktalara, güvenli bölgeden çıkmadan ve az hareketle nasıl gider? Dört yöntem karşılaştırılır, sonuçlar ve grafikler o klasörün sayfasındadır.

---

<div align="center"><sub><b>Ahmet Furkan Aktaş</b> · Bilgisayar Mühendisliği bitirme projesi</sub></div>

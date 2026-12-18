# Kameradan İnsan Kol Hareketlerini Gerçek Zamanlı Takip Edip Taklit Eden Robotik Kol

Bilgisayar Mühendisliği bitirme projesi kapsamında geliştirilmiş, **OpenCV + MediaPipe (Pose & Hands)** tabanlı gerçek zamanlı insan kolu takip ve **modüler sürücü (driver) mimarili** robotik kol kontrol yazılımıdır.

Sistem şu anda bilgisayar kameranızdan sağ kol hareketlerinizi (omuz yaw/pitch, dirsek pitch ve başparmak-işaret parmağı tutucu açıklığı) 3 boyutlu olarak algılayıp **PyBullet** 3B fizik simülasyonundaki **KUKA LBR iiwa** robotik kolunu anlık olarak hareket ettirir. İleride fiziksel donanım (**Raspberry Pi + PCA9685 + 3B baskı kol**) geldiğinde **ana koda (`main.py`) hiç dokunmadan** yalnızca `config.py` üzerinden çalışma modunu değiştirerek donanıma geçiş yapılabilir.

---

## Proje Mimarisi ve Klasör Yapısı

```text
BitirmeProje/
├── config.py                  # Kamera, EMA/deadband, eklem limitleri, PyBullet & RPi ayarları
├── vision_tracker.py          # OpenCV + MediaPipe (Pose + Hands) 3B kol & tutucu takibi
├── kinematics_filter.py       # 3B vektör kinematiği, EMA filtresi, deadband, occlusion koruması
├── main.py                    # Ana uygulama döngüsü ve gerçek zamanlı HUD ekranı
├── requirements.txt           # Python bağımlılıkları
├── README.md                  # Kurulum ve kullanım kılavuzu
└── drivers/
    ├── __init__.py            # Sürücü fabrikası (create_driver)
    ├── base_driver.py         # Soyut temel sürücü sınıfı (BaseRobotDriver)
    ├── pybullet_driver.py     # PyBullet 3B fizik simülatörü sürücüsü (KUKA iiwa + 3B tutucu)
    └── rpi_driver.py          # Raspberry Pi + PCA9685 (adafruit_servokit) sürücüsü
```

### Veri Akışı
```text
Kamera (640x480)
   └─► ArmVisionTracker (MediaPipe Pose 3B + Hands)
         └─► ArmKinematicsFilter (3B Vektör Açıları → Clamp → EMA → Deadband)
               └─► BaseRobotDriver (Soyut Arayüz)
                     ├──► PyBulletDriver  (ACTIVE_MODE = SIMULATION)
                     └──► RPiDriver       (ACTIVE_MODE = HARDWARE)
```

---

## Teknik Özellikler

- **3B Vektör Kinematiği (`kinematics_filter.py`):**
  - MediaPipe'ın metrik 3B koordinatlarından (`pose_world_landmarks`) omuz yatay dönüşü (`shoulder_yaw`), omuz dikey kaldırması (`shoulder_pitch`) ve dirsek bükülmesi (`elbow_pitch`) hesaplanır.
  - **Omuz Tekillik (Gimbal Lock) Koruması:** Kol vücudun yanında tamamen dik sarkarken yatay izdüşüm sıfıra yaklaştığında `shoulder_yaw` açısı kilitlenerek ani sıçramalar önlenir.
  - **Mesafe-Bağımsız Tutucu (Gripper):** Başparmak ucu (4) – işaret parmağı ucu (8) mesafesi avuç içi uzunluğuna (0–9) oranlanır; kameraya yaklaşıp uzaklaşsanız bile tutucu açısı tutarlı kalır.
- **Titreşim Giderme ve Güvenlik:**
  - **EMA (Üstel Hareketli Ortalama) Filtresi** + **Deadband (Ölü Bölge)** + **Mekanik Açı Sınırlandırması (Clamping)**.
  - **Occlusion (Kapanma) Koruması:** Kol veya el kameradan çıktığında ya da görünürlük skoru düştüğünde program çökmez, son güvenli açıyı korur.
- **Çift MediaPipe API Uyumluluğu:** Hem `mediapipe <= 0.10.30` (`mp.solutions`) hem de `mediapipe >= 0.10.31` (`mediapipe.tasks.vision`, ilk çalıştırmada `.task` modellerini otomatik indirir) sürümlerinde sorunsuz çalışır.

---

## Kurulum (Windows / Linux / macOS)

> **Not (Windows & PyBullet):** Python **3.10** veya **3.11** ortamında `pybullet` ön derlenmiş paket (wheel) olarak zahmetsizce kurulur. Python 3.12+ kullanıyorsanız PyBullet kaynak koddan derleme için *Microsoft C++ Build Tools* isteyebilir.

### 1. Sanal Ortam (Virtual Environment) Oluşturma

Windows PowerShell:
```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

Linux / macOS:
```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

### 2. Bağımlılıkları Yükleme

```bash
pip install -r requirements.txt
```

---

## Çalıştırma

### Simülasyon Modu (Varsayılan — PyBullet 3B)
```bash
python main.py
```

### Komut Satırından Mod Seçimi (İsteğe Bağlı)
```bash
python main.py --mode simulation
python main.py --mode hardware
```

### Klavye Kısayolları
| Tuş | İşlev |
| --- | --- |
| `q` veya `ESC` | Kamera, MediaPipe ve PyBullet kaynaklarını temiz biçimde kapatır |
| `r` | Filtreyi ve robotik kolu güvenli başlangıç pozisyonuna sıfırlar |

---

## PyBullet Eksen Yönü ve Ofset Kalibrasyonu

Robotun kameradaki hareketlerinize göre ters yönde dönmesi veya farklı bir başlangıç duruşu istemeniz durumunda `config.py` içindeki `PYBULLET_CONFIG.joint_mapping` tablosunu düzenlemeniz yeterlidir:

```python
"shoulder_yaw": PyBulletJointMap(
    joint_index=0,
    direction=-1.0,   # Hareket ters geliyorsa -1.0 <-> +1.0 yapın
    offset_deg=0.0,   # Başlangıç açısını kaydırmak için derece ekleyin
    scale=1.0,        # Hareket hassasiyet çarpanı
),
```

---

## İleride Raspberry Pi + PCA9685 Donanımına Geçiş

1. Raspberry Pi üzerinde I2C arayüzünü etkinleştirin (`sudo raspi-config` → Interface Options → I2C).
2. Servo sürücü kütüphanesini kurun:
   ```bash
   pip install adafruit-circuitpython-servokit adafruit-blinka
   ```
3. `config.py` dosyasında yalnızca şu satırı değiştirin:
   ```python
   ACTIVE_MODE: OperationMode = OperationMode.HARDWARE
   ```
4. Servo kanallarını ve fiziksel açı sınırlarını `config.py` içindeki `RPI_CONFIG.servo_mapping` bölümünden kendi 3B baskı kolunuza göre kalibre edin.
5. `python main.py` komutunu çalıştırın (`main.py` üzerinde hiçbir değişiklik yapmanız gerekmez).

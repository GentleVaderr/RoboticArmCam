"""
Proje genelindeki tüm yapılandırma sabitlerini ve donanım/simülasyon
parametrelerini barındıran merkezi ayar modülü.

Kullanıcı, ana koda (main.py) dokunmadan sadece ACTIVE_MODE değerini
değiştirerek PyBullet simülasyonundan Raspberry Pi donanımına geçebilir.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Literal


class OperationMode(str, Enum):
    """Sistemin çalışma modunu belirler."""

    SIMULATION = "SIMULATION"  # Bilgisayarda PyBullet 3B fizik simülasyonu
    HARDWARE = "HARDWARE"      # Raspberry Pi + PCA9685 fiziksel servo kontrolü


# =============================================================================
# 1. AKTİF ÇALIŞMA MODU
# =============================================================================
# Donanım geldiğinde bu satırı OperationMode.HARDWARE yapmanız yeterlidir.
ACTIVE_MODE: OperationMode = OperationMode.SIMULATION


# =============================================================================
# 2. KAMERA VE GÖRÜNTÜ İŞLEME AYARLARI
# =============================================================================
CAMERA_INDEX: int = 0
CAMERA_WIDTH: int = 640
CAMERA_HEIGHT: int = 480
CAMERA_FPS: int = 30

# Ekranda ayna görüntüsü gösterir (kullanıcı hareketlerini daha doğal görür).
# NOT: MediaPipe her zaman ham (çevrilmemiş) kare üzerinde çalıştırılır; böylece
# anatomik sağ/sol kol tespiti bozulmaz, ayna çevirme sadece görselleştirmede yapılır.
MIRROR_DISPLAY: bool = True

# Takip edilecek kol tarafı ("RIGHT" veya "LEFT")
TRACKED_ARM: Literal["RIGHT", "LEFT"] = "RIGHT"

# MediaPipe algılama ve takip güven eşikleri
POSE_MODEL_COMPLEXITY: int = 1  # 0: En hızlı, 1: Dengeli (önerilen), 2: En hassas
POSE_MIN_DETECTION_CONFIDENCE: float = 0.6
POSE_MIN_TRACKING_CONFIDENCE: float = 0.6

HANDS_MIN_DETECTION_CONFIDENCE: float = 0.6
HANDS_MIN_TRACKING_CONFIDENCE: float = 0.5

# Eklem noktası görünürlük eşiği (bu değerin altında occlusion kabul edilir)
MIN_LANDMARK_VISIBILITY: float = 0.5

# MediaPipe >= 0.10.31 (Tasks API) kullanıldığında .task modellerinin önbellek dizini
MODEL_CACHE_DIR: str = "models"
POSE_TASK_MODEL_URL: str = (
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
    "pose_landmarker_lite/float16/latest/pose_landmarker_lite.task"
)
HAND_TASK_MODEL_URL: str = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/latest/hand_landmarker.task"
)


# =============================================================================
# 3. FİLTRELEME, ÖLÜ BÖLGE (DEADBAND) VE TUTUCU KALİBRASYONU
# =============================================================================
# Üstel Hareketli Ortalama (EMA) katsayısı: (0.0, 1.0]
# Küçük değer -> daha pürüzsüz ama biraz daha gecikmeli hareket
# Büyük değer -> daha hızlı tepki ama daha fazla kamera titremesi
EMA_ALPHA: float = 0.25

# Ölü bölge (deadband) eşiği (derece).
# Yeni açı ile son çıkış açısı arasındaki fark bu değerden küçükse değişim yok sayılır.
DEADBAND_DEGREES: float = 1.5
GRIPPER_DEADBAND_DEGREES: float = 2.0

# Omuz tekilliği (gimbal lock) koruma oranı:
# Üst kol neredeyse tamamen aşağı sarkarken yatay izdüşüm çok küçülür ve yaw açısı
# gürültülü hale gelir. (yatay_uzunluk / kol_uzunluğu) bu eşiğin altındaysa yaw sabit tutulur.
YAW_SINGULARITY_RATIO: float = 0.18

# Tutucu (gripper) mesafe-bağımsız kalibrasyon oranları:
# Başparmak ucu (4) - İşaret parmağı ucu (8) mesafesinin, avuç içi referans uzunluğuna
# (Bilek 0 - Orta parmak kökü 9) bölünmesiyle elde edilir.
GRIPPER_MIN_RATIO: float = 0.22  # Parmaklar kapalı (0°)
GRIPPER_MAX_RATIO: float = 1.05  # Parmaklar tam açık (90°)


# =============================================================================
# 4. EKLEM AÇI LİMİTLERİ (GÜVENLİ MEKANİK SINIRLAR - DERECE)
# =============================================================================
JOINT_NAMES: tuple[str, ...] = (
    "shoulder_yaw",
    "shoulder_pitch",
    "elbow_pitch",
    "gripper",
)

JOINT_LIMITS: dict[str, tuple[float, float]] = {
    "shoulder_yaw": (-90.0, 90.0),    # -90° (sola/göğse) .. +90° (sağa/dışa)
    "shoulder_pitch": (0.0, 150.0),   # 0° (aşağı sarkık) .. 90° (yatay) .. 150° (yukarı)
    "elbow_pitch": (0.0, 135.0),      # 0° (düz kol) .. 135° (tam bükülü dirsek)
    "gripper": (0.0, 90.0),           # 0° (kapalı tutucu) .. 90° (tam açık tutucu)
}

# Sistem ilk açıldığında veya kamera kolu hiç görmediğinde kullanılan güvenli bekleme pozisyonu
DEFAULT_SAFE_ANGLES: dict[str, float] = {
    "shoulder_yaw": 0.0,
    "shoulder_pitch": 45.0,
    "elbow_pitch": 45.0,
    "gripper": 45.0,
}


# =============================================================================
# 5. PYBULLET SİMÜLASYON SÜRÜCÜSÜ AYARLARI
# =============================================================================
@dataclass(frozen=True)
class PyBulletJointMap:
    """
    İnsan eklem açısını (derece) PyBullet URDF eklem hedefine dönüştürür:
        robot_deg = offset_deg + direction * scale * human_deg
        robot_rad = radians(clamp(robot_deg, urdf_min_deg, urdf_max_deg))

    Robot hareketi ters geliyorsa sadece `direction` değerini +1.0 <-> -1.0 yapın.
    Başlangıç duruşunu kaydırmak için `offset_deg` değerini değiştirin.
    """

    joint_index: int | None       # URDF eklem indeksi (None ise yalnızca görsel gösterge)
    direction: float = 1.0        # +1.0: aynı yön, -1.0: ters eksen yönü
    offset_deg: float = 0.0       # Derece cinsinden açı ofseti
    scale: float = 1.0            # Hareket kazanç çarpanı
    max_force: float = 150.0      # PyBullet motor maksimum torku (Nm)
    position_gain: float = 0.15   # Konum kontrol kazancı (Kp)
    velocity_gain: float = 1.0    # Hız sönümleme kazancı (Kd)


@dataclass(frozen=True)
class PyBulletConfig:
    """PyBullet 3B fizik simülatörü ayarları."""

    urdf_path: str = "kuka_iiwa/model.urdf"
    use_fixed_base: bool = True
    base_position: tuple[float, float, float] = (0.0, 0.0, 0.0)
    gravity_z: float = -9.81
    simulation_steps_per_update: int = 4

    # 3B kamera başlangıç açısı (robotun arkasından-sağ çaprazdan doğal bakış)
    camera_distance: float = 1.65
    camera_yaw: float = -65.0
    camera_pitch: float = -22.0
    camera_target: tuple[float, float, float] = (0.0, 0.0, 0.55)

    # KUKA LBR iiwa (7 serbestlik dereceli) için insan -> robot eklem eşlemesi:
    #   Joint 0 (Z ekseni): Taban dönüşü       <- shoulder_yaw
    #   Joint 1 (Y ekseni): Omuz eğimi         <- shoulder_pitch
    #   Joint 3 (-Y ekseni): Dirsek bükülmesi  <- elbow_pitch
    #   Gripper: KUKA URDF'de yerleşik parmak olmadığından uç işlevci (link 6)
    #            üzerinde 3B gerçek zamanlı görsel tutucu çeneleri çizilir.
    #            İleride tutuculu özel URDF yüklerseniz joint_index verebilirsiniz.
    joint_mapping: dict[str, PyBulletJointMap] = field(
        default_factory=lambda: {
            "shoulder_yaw": PyBulletJointMap(
                joint_index=0,
                direction=-1.0,   # Sağ kol dışa (+yaw) -> robot sağa (-Y) döner
                offset_deg=0.0,
                scale=1.0,
            ),
            "shoulder_pitch": PyBulletJointMap(
                joint_index=1,
                direction=-1.0,   # İnsan kolu kalktıkça (+pitch) KUKA dikleşir (0°'ye yaklaşır)
                offset_deg=110.0, # 0° sarkık -> 110° aşağı; 145° yukarı -> ~1° dik
                scale=0.75,
            ),
            "elbow_pitch": PyBulletJointMap(
                joint_index=3,
                direction=1.0,    # İnsan dirseği büküldükçe (+elbow) robot ön kolu yukarı katlanır
                offset_deg=0.0,
                scale=0.85,
            ),
            "gripper": PyBulletJointMap(
                joint_index=None,  # Görsel 3B tutucu çeneleri ile temsil edilir
                direction=1.0,
                offset_deg=0.0,
                scale=1.0,
            ),
        }
    )

    # Kullanılmayan KUKA eklemlerinin (2, 4, 5, 6) sabit tutulacağı nötr açılar (derece)
    fixed_joint_targets_deg: dict[int, float] = field(
        default_factory=lambda: {
            2: 0.0,
            4: 0.0,
            5: -30.0,  # Uç işlevcinin doğal öne bakması için hafif bilek eğimi
            6: 0.0,
        }
    )

    # Görsel 3B tutucu çenelerinin bağlanacağı uç işlevci (end-effector) link indeksi
    end_effector_link_index: int = 6


PYBULLET_CONFIG = PyBulletConfig()


# =============================================================================
# 6. RASPBERRY PI + PCA9685 DONANIM SÜRÜCÜSÜ AYARLARI
# =============================================================================
@dataclass(frozen=True)
class ServoChannelMap:
    """Her eklemin PCA9685 kanal ve servo kalibrasyon bilgisi."""

    channel: int
    direction: float = 1.0
    offset_deg: float = 90.0      # İnsan 0° açısının servo üzerindeki karşılığı
    scale: float = 1.0
    actuation_range: int = 180    # Servo hareket aralığı (genellikle 180° veya 270°)
    min_pulse_us: int = 500       # MG996R / SG90 tipik alt PWM genişliği (µs)
    max_pulse_us: int = 2500      # MG996R / SG90 tipik üst PWM genişliği (µs)
    min_servo_deg: float = 0.0    # Fiziksel servo alt güvenlik sınırı
    max_servo_deg: float = 180.0  # Fiziksel servo üst güvenlik sınırı


@dataclass(frozen=True)
class RPiConfig:
    """Raspberry Pi + Adafruit PCA9685 16-Kanal PWM sürücü ayarları."""

    i2c_channels: int = 16
    i2c_address: int = 0x40
    pwm_frequency_hz: int = 50
    servo_mapping: dict[str, ServoChannelMap] = field(
        default_factory=lambda: {
            "shoulder_yaw": ServoChannelMap(
                channel=0,
                direction=1.0,
                offset_deg=90.0,  # -90°..+90° -> 0°..180°
                min_servo_deg=10.0,
                max_servo_deg=170.0,
            ),
            "shoulder_pitch": ServoChannelMap(
                channel=1,
                direction=1.0,
                offset_deg=15.0,  # 0°..150° -> 15°..165°
                min_servo_deg=15.0,
                max_servo_deg=165.0,
            ),
            "elbow_pitch": ServoChannelMap(
                channel=2,
                direction=1.0,
                offset_deg=20.0,  # 0°..135° -> 20°..155°
                min_servo_deg=20.0,
                max_servo_deg=155.0,
            ),
            "gripper": ServoChannelMap(
                channel=3,
                direction=1.0,
                offset_deg=20.0,  # 0°..90° -> 20°..110°
                min_servo_deg=20.0,
                max_servo_deg=110.0,
            ),
        }
    )


RPI_CONFIG = RPiConfig()

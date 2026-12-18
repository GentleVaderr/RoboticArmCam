"""
3B vektör matematiği ile insan kol eklem açılarının hesaplanması,
Üstel Hareketli Ortalama (EMA) filtresi, ölü bölge (deadband) uygulaması
ve güvenli mekanik açı sınırlandırması (clamping) modülü.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np

import config

Vec3 = tuple[float, float, float]
JointAngles = dict[str, float]


@dataclass(frozen=True)
class KinematicsResult:
    """Tek bir kare için hesaplanan ham ve filtrelenmiş eklem açıları."""

    raw_angles: JointAngles       # Filtre öncesi ham açılar (derece)
    filtered_angles: JointAngles  # EMA + deadband + clamp sonrası güvenli açılar (derece)
    arm_detected: bool            # Kol eklemleri bu karede geçerli mi?
    gripper_detected: bool        # El/tutucu bu karede geçerli mi?
    yaw_locked: bool              # Kol dik sarkıkken yaw tekillik koruması devrede mi?


def clamp(value: float, min_val: float, max_val: float) -> float:
    """Verilen değeri [min_val, max_val] aralığına hapseder."""
    return max(min_val, min(max_val, value))


class ArmKinematicsFilter:
    """
    Omuz, dirsek ve bilek 3B koordinatlarından eklem açılarını hesaplar;
    kamera kaynaklı titremeyi (jitter) gidermek için EMA + deadband uygular.

    Occlusion (eklemlerin kameradan kaybolması) durumunda çökmez ve son
    güvenli filtrelenmiş açıyı korur.
    """

    def __init__(
        self,
        ema_alpha: float = config.EMA_ALPHA,
        deadband_deg: float = config.DEADBAND_DEGREES,
        gripper_deadband_deg: float = config.GRIPPER_DEADBAND_DEGREES,
        joint_limits: dict[str, tuple[float, float]] | None = None,
        default_angles: JointAngles | None = None,
        tracked_arm: Literal["RIGHT", "LEFT"] = config.TRACKED_ARM,
        yaw_singularity_ratio: float = config.YAW_SINGULARITY_RATIO,
    ) -> None:
        if not (0.0 < ema_alpha <= 1.0):
            raise ValueError(f"EMA_ALPHA (0, 1] aralığında olmalıdır, gelen: {ema_alpha}")

        self.ema_alpha: float = ema_alpha
        self.deadband_deg: float = max(0.0, deadband_deg)
        self.gripper_deadband_deg: float = max(0.0, gripper_deadband_deg)
        self.joint_limits: dict[str, tuple[float, float]] = dict(
            joint_limits if joint_limits is not None else config.JOINT_LIMITS
        )
        self.default_angles: JointAngles = dict(
            default_angles if default_angles is not None else config.DEFAULT_SAFE_ANGLES
        )
        self.tracked_arm: Literal["RIGHT", "LEFT"] = tracked_arm
        self.yaw_singularity_ratio: float = yaw_singularity_ratio

        # Son güvenli durum (occlusion halinde bu açılar korunur)
        self._last_raw: JointAngles = {}
        self._ema_state: JointAngles = {}
        self._last_output: JointAngles = {}
        self.reset()

    def reset(self) -> None:
        """Filtre durumunu başlangıçtaki güvenli pozisyona sıfırlar."""
        for joint_name in config.JOINT_NAMES:
            low, high = self.joint_limits[joint_name]
            safe_val = clamp(self.default_angles.get(joint_name, 0.0), low, high)
            self._last_raw[joint_name] = safe_val
            self._ema_state[joint_name] = safe_val
            self._last_output[joint_name] = safe_val

    @property
    def last_safe_angles(self) -> JointAngles:
        """Son hesaplanan güvenli (filtrelenmiş) açıların bir kopyasını döndürür."""
        return dict(self._last_output)

    def _mediapipe_to_body_frame(self, vec_mp: np.ndarray) -> np.ndarray:
        """
        MediaPipe 3B koordinat eksenlerini sezgisel robotik gövde eksenlerine çevirir.

        MediaPipe (ham/çevrilmemiş kamera görüntüsünde kameraya bakan insan):
          +X: Görüntünün sağı (insanın anatomik SOL tarafı)
          +Y: Aşağı yön (yerçekimi yönü)
          +Z: Kameradan uzaklaşan derinlik (insanın arkası)

        Dönüştürülmüş Gövde Eksenleri (outward, forward, up):
          outward : Kolun gövdeden dışa açılma ekseni (+ = dışa, - = göğse doğru)
          forward : İleri eksen (+ = kameraya doğru, - = geriye)
          up      : Yukarı eksen (+ = tavana doğru, - = yere doğru)
        """
        x_mp, y_mp, z_mp = float(vec_mp[0]), float(vec_mp[1]), float(vec_mp[2])
        # Sağ kol için dışa yön -X_mp, sol kol için dışa yön +X_mp'dir.
        outward = -x_mp if self.tracked_arm == "RIGHT" else x_mp
        forward = -z_mp
        up = -y_mp
        return np.array([outward, forward, up], dtype=np.float64)

    def compute_arm_angles(
        self,
        shoulder: Vec3,
        elbow: Vec3,
        wrist: Vec3,
    ) -> tuple[dict[str, float], bool] | None:
        """
        Omuz, dirsek ve bilek 3B noktalarından ham kol açılarını (derece) hesaplar.

        Returns:
            (açılar_sözlüğü, yaw_kilitli_mi) veya vektörler dejenere ise None.
        """
        p_shoulder = np.asarray(shoulder, dtype=np.float64)
        p_elbow = np.asarray(elbow, dtype=np.float64)
        p_wrist = np.asarray(wrist, dtype=np.float64)

        # 1. Üst kol (omuz -> dirsek) ve ön kol (dirsek -> bilek) vektörleri
        upper_mp = p_elbow - p_shoulder
        forearm_mp = p_wrist - p_elbow

        norm_upper = float(np.linalg.norm(upper_mp))
        norm_forearm = float(np.linalg.norm(forearm_mp))
        if norm_upper < 1e-6 or norm_forearm < 1e-6:
            return None

        # 2. Üst kol vektörünü gövde koordinat sistemine taşı
        u_outward, u_forward, u_up = self._mediapipe_to_body_frame(upper_mp)

        # 3. Omuz Pitch (dikey kaldırma):
        #    Kol tamamen aşağı sarkıkken (u_up = -L, r_horiz = 0) -> 0°
        #    Kol yatayken (u_up = 0, r_horiz = L)                 -> 90°
        #    Kol yukarı kalktıkça (u_up > 0)                      -> 90°..180°
        r_horiz = math.hypot(u_outward, u_forward)
        shoulder_pitch = math.degrees(math.atan2(r_horiz, -u_up))

        # 4. Omuz Yaw (yatay sağ-sol dönüş):
        #    İleri (+forward) -> 0°, dışa (+outward) -> +90°, göğse (-outward) -> -90°
        #    Kol neredeyse tam dik aşağı sarkıyorsa gimbal lock'ı önlemek için son yaw korunur.
        yaw_locked = (r_horiz / norm_upper) < self.yaw_singularity_ratio
        if yaw_locked:
            shoulder_yaw = self._last_output["shoulder_yaw"]
        else:
            shoulder_yaw = math.degrees(math.atan2(u_outward, u_forward))

        # 5. Dirsek Pitch (dirsek bükülme açısı):
        #    v1 = dirsek -> omuz (-upper_mp), v2 = dirsek -> bilek (forearm_mp)
        #    İç açı düz kolda 180°, 90° bükmede 90° olur.
        #    Bükülme açısı = 180° - iç_açı  =>  0° (düz kol) .. 135° (bükülü)
        cos_theta = float(np.dot(-upper_mp, forearm_mp) / (norm_upper * norm_forearm))
        cos_theta = clamp(cos_theta, -1.0, 1.0)
        interior_deg = math.degrees(math.acos(cos_theta))
        elbow_pitch = 180.0 - interior_deg

        return (
            {
                "shoulder_yaw": shoulder_yaw,
                "shoulder_pitch": shoulder_pitch,
                "elbow_pitch": elbow_pitch,
            },
            yaw_locked,
        )

    def compute_gripper_angle(self, openness_ratio: float) -> float:
        """
        [0.0, 1.0] aralığındaki normalize tutucu açıklığını derece cinsine çevirir.
        0.0 -> alt limit (kapalı), 1.0 -> üst limit (tam açık).
        """
        ratio = clamp(openness_ratio, 0.0, 1.0)
        low, high = self.joint_limits["gripper"]
        return low + ratio * (high - low)

    def _filter_joint(self, joint_name: str, raw_angle: float) -> float:
        """
        Tek bir eklem için sırasıyla:
          1) Güvenli mekanik sınırlara hapsetme (clamping)
          2) Üstel Hareketli Ortalama (EMA) filtresi
          3) Ölü bölge (deadband) kontrolü
        uygular ve güncellenmiş güvenli açıyı döndürür.
        """
        low, high = self.joint_limits[joint_name]
        clamped_raw = clamp(raw_angle, low, high)
        self._last_raw[joint_name] = clamped_raw

        # EMA: y[t] = alpha * x[t] + (1 - alpha) * y[t-1]
        prev_ema = self._ema_state[joint_name]
        new_ema = self.ema_alpha * clamped_raw + (1.0 - self.ema_alpha) * prev_ema
        new_ema = clamp(new_ema, low, high)
        self._ema_state[joint_name] = new_ema

        # Deadband: değişim eşik değerden küçükse çıkış açısını değiştirme
        deadband = (
            self.gripper_deadband_deg
            if joint_name == "gripper"
            else self.deadband_deg
        )
        prev_out = self._last_output[joint_name]
        if abs(new_ema - prev_out) >= deadband:
            self._last_output[joint_name] = new_ema

        return self._last_output[joint_name]

    def update(
        self,
        shoulder: Vec3 | None,
        elbow: Vec3 | None,
        wrist: Vec3 | None,
        gripper_openness: float | None,
    ) -> KinematicsResult:
        """
        Yeni kare koordinatlarını işler, filtreler ve güvenli açıları döndürür.

        Kol veya el noktalarından herhangi biri None ise (occlusion) ilgili eklem
        grubu son güvenli değerinde sabit kalır ve sistem kesintisiz devam eder.
        """
        arm_detected = False
        gripper_detected = False
        yaw_locked = False

        # 1. Kol eklemleri (omuz yaw, omuz pitch, dirsek pitch)
        if shoulder is not None and elbow is not None and wrist is not None:
            computed = self.compute_arm_angles(shoulder, elbow, wrist)
            if computed is not None:
                arm_raw, yaw_locked = computed
                arm_detected = True
                for joint_name, raw_val in arm_raw.items():
                    self._filter_joint(joint_name, raw_val)

        # 2. Tutucu (gripper)
        if gripper_openness is not None:
            gripper_detected = True
            raw_gripper_deg = self.compute_gripper_angle(gripper_openness)
            self._filter_joint("gripper", raw_gripper_deg)

        return KinematicsResult(
            raw_angles=dict(self._last_raw),
            filtered_angles=dict(self._last_output),
            arm_detected=arm_detected,
            gripper_detected=gripper_detected,
            yaw_locked=yaw_locked,
        )

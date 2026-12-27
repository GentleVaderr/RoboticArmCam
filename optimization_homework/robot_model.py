"""
Mevcut BitirmeProje (KUKA LBR iiwa + PyBullet) yapılandırmasına doğrudan
bağlanan ileri kinematik (FK) ve analitik Jacobian modülü.

- Kök dizindeki `config.py` (`JOINT_LIMITS`, `PYBULLET_CONFIG`,
  `DEFAULT_SAFE_ANGLES`) ve `kinematics_filter.py` (`clamp`) modüllerini
  değiştirmeden içe aktarır.
- `kuka_iiwa/model.urdf` (pybullet_data) kinematik zincirini saf NumPy ile
  bire bir uygular; bu sayede hem deterministik SLSQP için makine hassasiyetinde
  analitik Jacobian sağlar hem de Differential Evolution'ın 30 bağımsız
  çalıştırması için çok hızlı çalışır.
- Ortamda `pybullet` kuruluysa `verify_against_pybullet()` ile `p.DIRECT`
  modundaki gerçek URDF çıktısıyla eşlik doğrulaması yapılabilir.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any

import numpy as np

# Kök proje dizinini sys.path'e ekleyerek mevcut modülleri değiştirilmeden içe aktar
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config  # noqa: E402
from kinematics_filter import clamp  # noqa: E402

# Aktif kontrol edilen 3 konum eklemi (sıra tüm optimizasyon boyunca sabittir)
ACTIVE_JOINT_NAMES: tuple[str, str, str] = (
    "shoulder_yaw",
    "shoulder_pitch",
    "elbow_pitch",
)

# pybullet_data/kuka_iiwa/model.urdf içindeki 7 döner eklemin (0..6) kesin origin
# ve sınır parametreleri: (xyz, rpy, lower_rad, upper_rad). Tüm eksenler (0, 0, 1).
_KUKA_URDF_JOINTS: tuple[tuple[tuple[float, float, float], tuple[float, float, float], float, float], ...] = (
    ((0.0, 0.0, 0.1575), (0.0, 0.0, 0.0), -2.96705972839, 2.96705972839),                  # joint 0 -> link_1
    ((0.0, 0.0, 0.2025), (1.57079632679, 0.0, 3.14159265359), -2.09439510239, 2.09439510239),  # joint 1 -> link_2
    ((0.0, 0.2045, 0.0), (1.57079632679, 0.0, 3.14159265359), -2.96705972839, 2.96705972839),  # joint 2 -> link_3
    ((0.0, 0.0, 0.2155), (1.57079632679, 0.0, 0.0), -2.09439510239, 2.09439510239),        # joint 3 -> link_4
    ((0.0, 0.1845, 0.0), (-1.57079632679, 3.14159265359, 0.0), -2.96705972839, 2.96705972839),  # joint 4 -> link_5
    ((0.0, 0.0, 0.2155), (1.57079632679, 0.0, 0.0), -2.09439510239, 2.09439510239),        # joint 5 -> link_6
    ((0.0, 0.081, 0.0), (-1.57079632679, 3.14159265359, 0.0), -3.05432619099, 3.05432619099),  # joint 6 -> link_7
)


def _rpy_to_matrix(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """URDF kuralına göre RPY (roll-pitch-yaw) -> 3x3 dönüş matrisi (Rz * Ry * Rx)."""
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]], dtype=np.float64)
    ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]], dtype=np.float64)
    rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return rz @ ry @ rx


class KukaArmKinematics:
    """
    Mevcut projedeki 3 aktif insan eklem açısını (shoulder_yaw, shoulder_pitch,
    elbow_pitch) KUKA LBR iiwa uç işlevci (link_7, PyBullet index 6) 3B dünya
    konumuna (metre) eşleyen kinematik model.

    İç hesaplamalar sayısal kararlılık için **radyan** cinsindendir.
    """

    def __init__(self, limit_scale: float = 1.0) -> None:
        """
        Args:
            limit_scale: Eklem açı limit aralığını merkez etrafında ölçekler.
                         1.0 -> `config.JOINT_LIMITS` ile bire bir aynı.
                         <1.0 -> duyarlılık analizi için daraltılmış sınırlar.
        """
        if not (0.1 <= limit_scale <= 1.0):
            raise ValueError(f"limit_scale [0.1, 1.0] aralığında olmalıdır, gelen: {limit_scale}")

        self.limit_scale = float(limit_scale)
        self.pb_cfg = config.PYBULLET_CONFIG
        self.base_pos = np.asarray(self.pb_cfg.base_position, dtype=np.float64)

        # İnsan eklem limitlerini (radyan) hesapla
        lows_deg: list[float] = []
        highs_deg: list[float] = []
        for name in ACTIVE_JOINT_NAMES:
            lo, hi = config.JOINT_LIMITS[name]
            mid = 0.5 * (lo + hi)
            half = 0.5 * (hi - lo) * self.limit_scale
            lows_deg.append(mid - half)
            highs_deg.append(mid + half)

        self.bounds_deg = np.column_stack([lows_deg, highs_deg]).astype(np.float64)
        self.bounds_rad = np.deg2rad(self.bounds_deg)

        # Güvenli başlangıç pozisyonu (radyan)
        safe_deg = np.array(
            [
                clamp(
                    config.DEFAULT_SAFE_ANGLES[name],
                    float(self.bounds_deg[i, 0]),
                    float(self.bounds_deg[i, 1]),
                )
                for i, name in enumerate(ACTIVE_JOINT_NAMES)
            ],
            dtype=np.float64,
        )
        self.default_angles_deg = safe_deg
        self.default_angles_rad = np.deg2rad(safe_deg)

        # İnsan -> KUKA URDF eşleme katsayıları
        self.urdf_indices: list[int] = []
        self.directions = np.zeros(3, dtype=np.float64)
        self.scales = np.zeros(3, dtype=np.float64)
        self.offsets_rad = np.zeros(3, dtype=np.float64)
        for i, name in enumerate(ACTIVE_JOINT_NAMES):
            mp = self.pb_cfg.joint_mapping[name]
            if mp.joint_index is None:
                raise ValueError(f"Aktif eklem {name} için joint_index None olamaz.")
            self.urdf_indices.append(int(mp.joint_index))
            self.directions[i] = float(mp.direction)
            self.scales[i] = float(mp.scale)
            self.offsets_rad[i] = math.radians(float(mp.offset_deg))

        self.gains = self.directions * self.scales  # d(q_robot)/d(theta_human)

        # Sabit URDF eklemleri (2, 4, 5, 6)
        self.fixed_q = np.zeros(7, dtype=np.float64)
        for j_idx, deg_val in self.pb_cfg.fixed_joint_targets_deg.items():
            lo_u, hi_u = _KUKA_URDF_JOINTS[j_idx][2], _KUKA_URDF_JOINTS[j_idx][3]
            self.fixed_q[j_idx] = clamp(math.radians(float(deg_val)), lo_u, hi_u)

        # Ön-hesaplanmış sabit URDF origin matrisleri
        self._origin_xyz = [np.asarray(j[0], dtype=np.float64) for j in _KUKA_URDF_JOINTS]
        self._origin_rot = [_rpy_to_matrix(*j[1]) for j in _KUKA_URDF_JOINTS]
        self._urdf_low = np.array([j[2] for j in _KUKA_URDF_JOINTS], dtype=np.float64)
        self._urdf_high = np.array([j[3] for j in _KUKA_URDF_JOINTS], dtype=np.float64)

        # Sabit dönüşleri önceden çarp (vektörleştirilmiş hızlı FK için)
        self._rot_q2 = self._rz_scalar(self.fixed_q[2])
        self._rot_q4 = self._rz_scalar(self.fixed_q[4])
        self._rot_q5 = self._rz_scalar(self.fixed_q[5])
        self._rot_q6 = self._rz_scalar(self.fixed_q[6])
        self._T_origin_fixed: dict[int, np.ndarray] = {
            j: self._origin_rot[j] @ self._rz_scalar(self.fixed_q[j])
            for j in (2, 4, 5, 6)
        }

    @staticmethod
    def _rz_scalar(angle: float) -> np.ndarray:
        c, s = math.cos(angle), math.sin(angle)
        return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)

    def human_to_robot_q(self, theta_rad: np.ndarray) -> np.ndarray:
        """3 boyutlu insan eklem açılarını (rad) 7 boyutlu KUKA URDF vektörüne çevirir."""
        q = self.fixed_q.copy()
        for i, j_idx in enumerate(self.urdf_indices):
            val = self.offsets_rad[i] + self.gains[i] * float(theta_rad[i])
            q[j_idx] = clamp(val, float(self._urdf_low[j_idx]), float(self._urdf_high[j_idx]))
        return q

    def robot_q_to_human(self, q_rad: np.ndarray) -> np.ndarray:
        """7 boyutlu KUKA URDF eklem vektörünü 3 boyutlu insan açılarına (rad) geri eşler."""
        theta = np.zeros(3, dtype=np.float64)
        for i, j_idx in enumerate(self.urdf_indices):
            raw = (float(q_rad[j_idx]) - self.offsets_rad[i]) / self.gains[i]
            theta[i] = clamp(raw, float(self.bounds_rad[i, 0]), float(self.bounds_rad[i, 1]))
        return theta

    def forward_kinematics_and_jacobian(
        self, theta_rad: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Tek bir açı vektörü için uç işlevci konumunu (3,) ve analitik konum
        Jacobian'ını (3, 3) döndürür: J[:, i] = d(p_ee)/d(theta_human[i]).
        """
        q = self.human_to_robot_q(theta_rad)
        pos = self.base_pos.copy()
        rot = np.eye(3, dtype=np.float64)

        joint_origins = [np.zeros(3, dtype=np.float64)] * 7
        joint_axes = [np.zeros(3, dtype=np.float64)] * 7

        ee_idx = int(self.pb_cfg.end_effector_link_index)
        for j in range(ee_idx + 1):
            pos = pos + rot @ self._origin_xyz[j]
            rot = rot @ self._origin_rot[j]
            joint_origins[j] = pos.copy()
            joint_axes[j] = rot[:, 2].copy()  # Tüm KUKA eklemlerinin yerel ekseni +Z
            rot = rot @ self._rz_scalar(float(q[j]))

        p_ee = pos
        jac = np.zeros((3, 3), dtype=np.float64)
        for i, j_idx in enumerate(self.urdf_indices):
            jac[:, i] = self.gains[i] * np.cross(joint_axes[j_idx], p_ee - joint_origins[j_idx])
        return p_ee, jac

    def forward_kinematics(self, theta_rad: np.ndarray) -> np.ndarray:
        """Tek bir açı vektörü (3,) için uç işlevci konumunu (3,) metre cinsinden döndürür."""
        p_ee, _ = self.forward_kinematics_and_jacobian(theta_rad)
        return p_ee

    def forward_kinematics_batch(self, theta_batch: np.ndarray) -> np.ndarray:
        """
        Vektörleştirilmiş ileri kinematik.

        Args:
            theta_batch: Şekli (..., 3) olan radyan açı dizisi.

        Returns:
            Şekli (..., 3) olan uç işlevci 3B konum dizisi (metre).
        """
        arr = np.asarray(theta_batch, dtype=np.float64)
        orig_shape = arr.shape
        flat = arr.reshape(-1, 3)
        m = flat.shape[0]

        q0 = np.clip(self.offsets_rad[0] + self.gains[0] * flat[:, 0], self._urdf_low[0], self._urdf_high[0])
        q1 = np.clip(self.offsets_rad[1] + self.gains[1] * flat[:, 1], self._urdf_low[1], self._urdf_high[1])
        q3 = np.clip(self.offsets_rad[2] + self.gains[2] * flat[:, 2], self._urdf_low[3], self._urdf_high[3])

        def rz_batch(ang: np.ndarray) -> np.ndarray:
            c = np.cos(ang)
            s = np.sin(ang)
            out = np.zeros((m, 3, 3), dtype=np.float64)
            out[:, 0, 0] = c
            out[:, 0, 1] = -s
            out[:, 1, 0] = s
            out[:, 1, 1] = c
            out[:, 2, 2] = 1.0
            return out

        pos = np.broadcast_to(self.base_pos, (m, 3)).copy()
        rot = np.broadcast_to(np.eye(3, dtype=np.float64), (m, 3, 3)).copy()

        active_q_map = {0: q0, 1: q1, 3: q3}
        ee_idx = int(self.pb_cfg.end_effector_link_index)
        for j in range(ee_idx + 1):
            pos = pos + np.einsum("mij,j->mi", rot, self._origin_xyz[j])
            if j in active_q_map:
                rot = rot @ self._origin_rot[j] @ rz_batch(active_q_map[j])
            else:
                rot = rot @ self._T_origin_fixed[j]

        return pos.reshape(orig_shape)

    def to_angles_dict_deg(
        self, theta_rad: np.ndarray, gripper_deg: float | None = None
    ) -> dict[str, float]:
        """Optimizasyon çıktısını `PyBulletDriver.set_joint_angles()` formatına çevirir."""
        deg = np.rad2deg(theta_rad)
        g_val = config.DEFAULT_SAFE_ANGLES["gripper"] if gripper_deg is None else float(gripper_deg)
        return {
            "shoulder_yaw": float(deg[0]),
            "shoulder_pitch": float(deg[1]),
            "elbow_pitch": float(deg[2]),
            "gripper": g_val,
        }

    def check_jacobian_finite_diff(self, n_samples: int = 20, seed: int = 0) -> float:
        """Analitik Jacobian ile merkezi sonlu fark arasındaki maksimum hatayı döndürür."""
        rng = np.random.default_rng(seed)
        eps = 1e-7
        max_err = 0.0
        for _ in range(n_samples):
            lo = self.bounds_rad[:, 0] + 1e-4
            hi = self.bounds_rad[:, 1] - 1e-4
            th = rng.uniform(lo, hi)
            _, jac_ana = self.forward_kinematics_and_jacobian(th)
            jac_num = np.zeros((3, 3), dtype=np.float64)
            for i in range(3):
                dp = np.zeros(3, dtype=np.float64)
                dp[i] = eps
                jac_num[:, i] = (self.forward_kinematics(th + dp) - self.forward_kinematics(th - dp)) / (2.0 * eps)
            max_err = max(max_err, float(np.max(np.abs(jac_ana - jac_num))))
        return max_err

    def verify_against_pybullet(self, n_samples: int = 50, seed: int = 42) -> dict[str, Any]:
        """
        Saf NumPy ileri kinematiğini PyBullet (DIRECT mod) gerçek URDF modeliyle
        karşılaştırır. PyBullet kurulu değilse `available=False` döner.
        """
        try:
            import pybullet as p
            import pybullet_data
        except ImportError:
            return {"available": False, "max_error_m": None, "mean_error_m": None}

        cid = p.connect(p.DIRECT)
        try:
            p.setAdditionalSearchPath(pybullet_data.getDataPath(), physicsClientId=cid)
            robot_id = p.loadURDF(
                self.pb_cfg.urdf_path,
                basePosition=list(self.pb_cfg.base_position),
                useFixedBase=self.pb_cfg.use_fixed_base,
                physicsClientId=cid,
            )
            rng = np.random.default_rng(seed)
            errors: list[float] = []
            ee_idx = int(self.pb_cfg.end_effector_link_index)
            for _ in range(n_samples):
                th = rng.uniform(self.bounds_rad[:, 0], self.bounds_rad[:, 1])
                q = self.human_to_robot_q(th)
                for j in range(7):
                    p.resetJointState(robot_id, j, float(q[j]), physicsClientId=cid)
                state = p.getLinkState(robot_id, ee_idx, computeForwardKinematics=True, physicsClientId=cid)
                p_pb = np.asarray(state[4], dtype=np.float64)
                p_np = self.forward_kinematics(th)
                errors.append(float(np.linalg.norm(p_pb - p_np)))

            return {
                "available": True,
                "n_samples": n_samples,
                "max_error_m": float(np.max(errors)),
                "mean_error_m": float(np.mean(errors)),
            }
        finally:
            if p.isConnected(cid):
                p.disconnect(cid)


def main() -> None:
    model = KukaArmKinematics()
    print("=== KUKA LBR iiwa Kinematik Model Doğrulaması ===")
    print(f"Aktif eklemler : {ACTIVE_JOINT_NAMES}")
    print(f"Sınırlar (deg) : {model.bounds_deg.tolist()}")
    print(f"Başlangıç (deg): {model.default_angles_deg.tolist()}")
    print(f"Başlangıç FK(m): {np.round(model.forward_kinematics(model.default_angles_rad), 6).tolist()}")

    # Batch vs scalar kontrolü
    rng = np.random.default_rng(7)
    pts = rng.uniform(model.bounds_rad[:, 0], model.bounds_rad[:, 1], size=(10, 3))
    p_batch = model.forward_kinematics_batch(pts)
    p_scalar = np.vstack([model.forward_kinematics(pt) for pt in pts])
    print(f"Batch-Skaler maks fark (m): {np.max(np.abs(p_batch - p_scalar)):.3e}")

    jac_err = model.check_jacobian_finite_diff()
    print(f"Analitik-Sayısal Jacobian maks fark: {jac_err:.3e}")

    pb_res = model.verify_against_pybullet()
    if pb_res["available"]:
        print(
            f"PyBullet DIRECT eşlik testi ({pb_res['n_samples']} örnek): "
            f"maks hata = {pb_res['max_error_m']:.3e} m, "
            f"ort hata = {pb_res['mean_error_m']:.3e} m"
        )
    else:
        print("PyBullet kurulu değil; URDF eşlik testi atlandı.")


if __name__ == "__main__":
    main()

"""
Doğrusal Olmayan Programlama (NLP) model tanımı ve 3 ölçekli test senaryoları.

Amaç Fonksiyonu (N yörünge noktası, 3N karar değişkeni):
    J(theta) = sum_{k=1}^N || p_FK(theta_k) - p_target_k ||_2^2
             + lambda_smooth * sum_{k=1}^N || theta_k - theta_{k-1} ||_2^2

Kısıtlar:
    1) Eklem açı sınırları (box bounds): theta_min <= theta_k <= theta_max
    2) Zemin güvenlik kısıtı: g1(theta_k) = z_FK(theta_k) - z_min >= 0
    3) Çalışma alanı yarıçap kısıtı: g2(theta_k) = r_max^2 - (x^2 + y^2) >= 0
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

from robot_model import KukaArmKinematics

ScaleName = Literal["kucuk", "orta", "buyuk"]

SCALE_POINT_COUNTS: dict[ScaleName, int] = {
    "kucuk": 5,
    "orta": 15,
    "buyuk": 30,
}

SCALE_LABELS_TR: dict[ScaleName, str] = {
    "kucuk": "Küçük Ölçek (N=5, 15 değ.)",
    "orta": "Orta Ölçek (N=15, 45 değ.)",
    "buyuk": "Büyük Ölçek (N=30, 90 değ.)",
}


@dataclass(frozen=True)
class NLPConfig:
    """NLP problemi hiperparametre ve kısıt sabitleri."""

    lambda_smooth: float = 0.02    # Hareket yumuşatma katsayısı (m^2 / rad^2)
    z_min: float = 0.55            # Zemin / çalışma masası güvenlik yüksekliği (metre)
    r_max: float = 0.78            # Maksimum yatay çalışma yarıçapı (metre)
    penalty_weight: float = 1000.0 # Stokastik çözücüler (DE) için dış ceza katsayısı


@dataclass(frozen=True)
class TrajectoryScenario:
    """Tek bir deney senaryosunun hedef noktaları ve meta verisi."""

    name: str
    targets: np.ndarray           # (N, 3) metre cinsinden hedef konumlar
    reference_angles_rad: np.ndarray  # (N, 3) üretici referans açılar (bilgi amaçlı)
    theta_init_rad: np.ndarray    # (3,) başlangıç sabit eklem açısı (theta_0)
    description: str


def generate_trajectory(
    model: KukaArmKinematics,
    n_points: int,
    name: str = "custom",
    seed: int = 42,
    include_boundary_challenges: bool = True,
) -> TrajectoryScenario:
    """
    KUKA iiwa çalışma alanı içinde (artı kısıtları tetiklemek için birkaç
    düşük irtifalı / dış sınır yakını nokta içeren) deterministik 3B yörünge üretir.
    """
    rng = np.random.default_rng(seed)
    t = np.linspace(0.0, 1.0, n_points)

    if n_points <= 7:
        # Basit alma-bırakma (pick-and-place) arkı
        yaw_deg = np.linspace(-35.0, 40.0, n_points)
        pitch_deg = np.array([38.0 + 48.0 * np.sin(np.pi * u) for u in t])
        elbow_deg = np.array([58.0 + 34.0 * (1.0 - np.cos(2.0 * np.pi * u)) * 0.5 for u in t])
        desc = "Basit 3B alma-bırakma arkı"
    elif n_points <= 18:
        # 3B eliptik/sinüzoidal takip yörüngesi (hafif kamera gürültülü)
        yaw_deg = 52.0 * np.sin(2.0 * np.pi * t)
        pitch_deg = 68.0 + 32.0 * np.cos(2.0 * np.pi * t)
        elbow_deg = 72.0 + 28.0 * np.sin(2.0 * np.pi * t + np.pi / 4.0)
        desc = "3B eliptik sürekli takip yörüngesi"
    else:
        # Çok segmentli, hızlı yön değişimli karmaşık 3B çalışma yolu
        yaw_deg = 62.0 * np.sin(3.0 * np.pi * t) + 10.0 * np.cos(7.0 * np.pi * t)
        pitch_deg = 70.0 + 34.0 * np.sin(2.0 * np.pi * t - 0.4)
        elbow_deg = 74.0 + 30.0 * np.cos(4.0 * np.pi * t)
        desc = "Çok segmentli karmaşık 3B yörünge"

    ref_deg = np.column_stack([yaw_deg, pitch_deg, elbow_deg])
    # Eklem sınırları içinde tut (kısıtlı testler için hafif marj)
    ref_deg[:, 0] = np.clip(ref_deg[:, 0], model.bounds_deg[0, 0] + 2.0, model.bounds_deg[0, 1] - 2.0)
    ref_deg[:, 1] = np.clip(ref_deg[:, 1], model.bounds_deg[1, 0] + 2.0, model.bounds_deg[1, 1] - 2.0)
    ref_deg[:, 2] = np.clip(ref_deg[:, 2], model.bounds_deg[2, 0] + 2.0, model.bounds_deg[2, 1] - 2.0)

    ref_rad = np.deg2rad(ref_deg)
    targets = model.forward_kinematics_batch(ref_rad)

    # Gerçekçi küçük kamera ölçüm gürültüsü (±6 mm)
    if n_points >= 10:
        targets = targets + rng.normal(0.0, 0.006, size=targets.shape)

    # Normal noktaları güvenli çalışma alanı (r <= 0.72 m, z >= 0.62 m) içinde tut
    for k in range(n_points):
        r_xy = float(np.hypot(targets[k, 0], targets[k, 1]))
        if r_xy > 0.72:
            s = 0.72 / r_xy
            targets[k, 0] *= s
            targets[k, 1] *= s
        if targets[k, 2] < 0.62:
            targets[k, 2] = 0.62

    # Zemin/masa (z_min=0.55) ve çalışma yarıçapı (r_max=0.78) kısıtlarının her
    # ikisinin de gerçekten devreye girdiğini göstermek için birkaç noktayı
    # ulaşılabilir sınırın hafifçe (~5-8 cm) dışına it
    if include_boundary_challenges and n_points >= 5:
        if n_points <= 7:
            low_indices = [1]
        elif n_points <= 18:
            low_indices = [2, n_points // 2]
        else:
            low_indices = [max(1, n_points // 8), n_points // 2, min(n_points - 3, (3 * n_points) // 4)]
        for idx in sorted(set(low_indices)):
            r_xy = float(np.hypot(targets[idx, 0], targets[idx, 1]))
            if r_xy > 1e-4:
                scale_low = 0.74 / r_xy  # z=0.47 m'ye yakın ulaşılabilir yarıçap
                targets[idx, 0] *= scale_low
                targets[idx, 1] *= scale_low
            targets[idx, 2] = 0.47  # z_min = 0.55 m'nin 8 cm altında

        far_idx = n_points - 2
        if far_idx not in low_indices:
            r_xy = float(np.hypot(targets[far_idx, 0], targets[far_idx, 1]))
            if r_xy > 1e-4:
                scale_r = 0.83 / r_xy  # r_max = 0.78 m'nin 5 cm dışında
                targets[far_idx, 0] *= scale_r
                targets[far_idx, 1] *= scale_r
                targets[far_idx, 2] = 0.66

    return TrajectoryScenario(
        name=name,
        targets=targets,
        reference_angles_rad=ref_rad,
        theta_init_rad=model.default_angles_rad.copy(),
        description=desc,
    )


def generate_scenario(model: KukaArmKinematics, scale: ScaleName, seed: int = 42) -> TrajectoryScenario:
    """Standart 3 ölçekten ('kucuk', 'orta', 'buyuk') birini döndürür."""
    return generate_trajectory(
        model=model,
        n_points=SCALE_POINT_COUNTS[scale],
        name=scale,
        seed=seed,
        include_boundary_challenges=True,
    )


class RobotTrajectoryNLP:
    """
    Tek nokta (3-D) ve eşzamanlı yörünge (3N-D) NLP problemleri için amaç
    fonksiyonu, analitik gradyan, kısıtlar ve ceza fonksiyonlarını sağlar.
    """

    def __init__(self, model: KukaArmKinematics, cfg: NLPConfig = NLPConfig()) -> None:
        self.model = model
        self.cfg = cfg

    # ------------------------------------------------------------------
    # 1. Tek Nokta (Ardışık 3-D) Formülasyon
    # ------------------------------------------------------------------
    def single_objective_and_grad(
        self, theta: np.ndarray, target: np.ndarray, theta_prev: np.ndarray
    ) -> tuple[float, np.ndarray]:
        p_ee, jac = self.model.forward_kinematics_and_jacobian(theta)
        err = p_ee - target
        diff = theta - theta_prev
        lam = self.cfg.lambda_smooth
        val = float(np.dot(err, err) + lam * np.dot(diff, diff))
        grad = 2.0 * (jac.T @ err) + 2.0 * lam * diff
        return val, grad

    def single_constraints(self, theta: np.ndarray) -> np.ndarray:
        """SLSQP kuralına göre g(theta) >= 0 olmalıdır."""
        p_ee = self.model.forward_kinematics(theta)
        g_z = p_ee[2] - self.cfg.z_min
        g_r = self.cfg.r_max ** 2 - (p_ee[0] ** 2 + p_ee[1] ** 2)
        return np.array([g_z, g_r], dtype=np.float64)

    def single_constraints_jac(self, theta: np.ndarray) -> np.ndarray:
        """Tek nokta kısıtlarının (2, 3) analitik Jacobian'ı."""
        p_ee, jac = self.model.forward_kinematics_and_jacobian(theta)
        dg_z = jac[2, :]
        dg_r = -2.0 * (p_ee[0] * jac[0, :] + p_ee[1] * jac[1, :])
        return np.vstack([dg_z, dg_r])

    def single_penalized_batch(
        self, theta_batch: np.ndarray, target: np.ndarray, theta_prev: np.ndarray
    ) -> np.ndarray:
        """
        Vektörleştirilmiş dış ceza (exterior penalty) amaç fonksiyonu.
        `scipy.optimize.differential_evolution(..., vectorized=True)` için
        theta_batch şekli (M, 3) alır ve (M,) döndürür.
        """
        p_ee = self.model.forward_kinematics_batch(theta_batch)
        err = p_ee - target[None, :]
        diff = theta_batch - theta_prev[None, :]
        obj = np.sum(err * err, axis=1) + self.cfg.lambda_smooth * np.sum(diff * diff, axis=1)

        viol_z = np.maximum(0.0, self.cfg.z_min - p_ee[:, 2])
        r_xy = np.hypot(p_ee[:, 0], p_ee[:, 1])
        viol_r = np.maximum(0.0, r_xy - self.cfg.r_max)
        penalty = self.cfg.penalty_weight * (viol_z ** 2 + viol_r ** 2)
        return obj + penalty

    # ------------------------------------------------------------------
    # 2. Eşzamanlı Yörünge (3N-D) Formülasyon
    # ------------------------------------------------------------------
    def trajectory_objective_and_grad(
        self, x: np.ndarray, targets: np.ndarray, theta_init: np.ndarray
    ) -> tuple[float, np.ndarray]:
        n = targets.shape[0]
        thetas = x.reshape(n, 3)
        lam = self.cfg.lambda_smooth

        total = 0.0
        grad = np.zeros((n, 3), dtype=np.float64)
        for k in range(n):
            p_ee, jac = self.model.forward_kinematics_and_jacobian(thetas[k])
            err = p_ee - targets[k]
            prev = theta_init if k == 0 else thetas[k - 1]
            diff = thetas[k] - prev

            total += float(np.dot(err, err) + lam * np.dot(diff, diff))
            grad[k] += 2.0 * (jac.T @ err) + 2.0 * lam * diff
            if k > 0:
                grad[k - 1] -= 2.0 * lam * diff

        return total, grad.ravel()

    def trajectory_constraints(self, x: np.ndarray, n_points: int) -> np.ndarray:
        """Tüm yörünge boyunca 2N adet eşitsizlik kısıtı: g(x) >= 0."""
        thetas = x.reshape(n_points, 3)
        p_ee = self.model.forward_kinematics_batch(thetas)
        g_z = p_ee[:, 2] - self.cfg.z_min
        g_r = self.cfg.r_max ** 2 - (p_ee[:, 0] ** 2 + p_ee[:, 1] ** 2)
        out = np.empty(2 * n_points, dtype=np.float64)
        out[0::2] = g_z
        out[1::2] = g_r
        return out

    def trajectory_constraints_jac(self, x: np.ndarray, n_points: int) -> np.ndarray:
        """Blok-köşegen (2N, 3N) kısıt Jacobian matrisi."""
        thetas = x.reshape(n_points, 3)
        j_mat = np.zeros((2 * n_points, 3 * n_points), dtype=np.float64)
        for k in range(n_points):
            p_ee, jac = self.model.forward_kinematics_and_jacobian(thetas[k])
            j_mat[2 * k, 3 * k : 3 * k + 3] = jac[2, :]
            j_mat[2 * k + 1, 3 * k : 3 * k + 3] = -2.0 * (p_ee[0] * jac[0, :] + p_ee[1] * jac[1, :])
        return j_mat

    # ------------------------------------------------------------------
    # 3. Ortak Değerlendirme Metrikleri
    # ------------------------------------------------------------------
    def evaluate_solution(
        self, thetas: np.ndarray, targets: np.ndarray, theta_init: np.ndarray
    ) -> dict[str, float]:
        """Herhangi bir çözücünün ürettiği (N, 3) yörüngeyi aynı metriklerle ölçer."""
        p_ee = self.model.forward_kinematics_batch(thetas)
        errs_m = np.linalg.norm(p_ee - targets, axis=1)

        # Kısıt ihlalleri (metre)
        viol_z = np.maximum(0.0, self.cfg.z_min - p_ee[:, 2])
        r_xy = np.hypot(p_ee[:, 0], p_ee[:, 1])
        viol_r = np.maximum(0.0, r_xy - self.cfg.r_max)
        max_viol_m = float(max(np.max(viol_z), np.max(viol_r)))

        # Eklem hareketi ve yumuşaklık
        seq = np.vstack([theta_init[None, :], thetas])
        diffs_rad = np.diff(seq, axis=0)
        smooth_sq_rad2 = float(np.sum(diffs_rad * diffs_rad))
        total_joint_move_deg = float(np.sum(np.abs(np.rad2deg(diffs_rad))))
        max_step_deg = float(np.max(np.abs(np.rad2deg(diffs_rad))))

        pos_sq_m2 = float(np.sum(errs_m * errs_m))
        objective = pos_sq_m2 + self.cfg.lambda_smooth * smooth_sq_rad2

        return {
            "objective": objective,
            "pos_cost_m2": pos_sq_m2,
            "smooth_cost_rad2": smooth_sq_rad2,
            "mean_error_mm": float(np.mean(errs_m) * 1000.0),
            "rmse_error_mm": float(np.sqrt(np.mean(errs_m * errs_m)) * 1000.0),
            "max_error_mm": float(np.max(errs_m) * 1000.0),
            "total_joint_move_deg": total_joint_move_deg,
            "max_step_deg": max_step_deg,
            "max_violation_m": max_viol_m,
            "max_violation_mm": max_viol_m * 1000.0,
            "min_z_m": float(np.min(p_ee[:, 2])),
            "max_r_m": float(np.max(r_xy)),
        }

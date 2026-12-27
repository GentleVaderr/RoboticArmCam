"""
Duyarlılık ve Senaryo Analizi Script'i.

Orta ölçek (N=15) taban alınarak 4 farklı parametre değişiminin konum hatası,
hareket yumuşaklığı, kısıt ihlali ve çözüm süresine etkisini `SLSQP_Eszamanli`
üzerinde sistematik olarak ölçer:
  1. Yumuşatma katsayısı `lambda`: [0.0, 0.001, 0.01, 0.05, 0.1, 0.25, 0.5, 1.0]
  2. Eklem açı limitlerinin daraltılması (`limit_scale`): [1.0, 0.9, 0.8, 0.7, 0.6, 0.5]
  3. Hedef nokta sayısı artışı (`N`): [5, 10, 15, 20, 30, 40, 50]
  4. Zemin güvenlik yüksekliği (`z_min`): [0.15, 0.25, 0.35, 0.45, 0.55] m

Çıktılar (`optimization_homework/results/`):
  - `sensitivity_lambda.csv`
  - `sensitivity_limits.csv`
  - `sensitivity_num_points.csv`
  - `sensitivity_zmin.csv`
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

HOMEWORK_DIR = Path(__file__).resolve().parent
RESULTS_DIR = HOMEWORK_DIR / "results"
if str(HOMEWORK_DIR) not in sys.path:
    sys.path.insert(0, str(HOMEWORK_DIR))

from nlp_model import (  # noqa: E402
    NLPConfig,
    RobotTrajectoryNLP,
    generate_scenario,
    generate_trajectory,
)
from robot_model import KukaArmKinematics  # noqa: E402
from solvers import solve_slsqp_simultaneous  # noqa: E402


def _extract_row(param_name: str, param_val: float | int, res: Any) -> dict[str, Any]:
    m = res.metrics
    return {
        param_name: param_val,
        "objective": m["objective"],
        "rmse_error_mm": m["rmse_error_mm"],
        "mean_error_mm": m["mean_error_mm"],
        "max_error_mm": m["max_error_mm"],
        "total_joint_move_deg": m["total_joint_move_deg"],
        "max_step_deg": m["max_step_deg"],
        "smooth_cost_rad2": m["smooth_cost_rad2"],
        "max_violation_mm": m["max_violation_mm"],
        "min_z_m": m["min_z_m"],
        "runtime_ms": res.runtime_ms,
        "iterations": res.iterations,
        "nfev": res.nfev,
        "success": res.success,
    }


def run_sensitivity_analyses(seed: int = 42) -> dict[str, pd.DataFrame]:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    base_model = KukaArmKinematics(limit_scale=1.0)
    base_scenario = generate_scenario(base_model, "orta", seed=seed)

    print("========================================================================")
    print("  DUYARLILIK VE SENARYO ANALİZİ (Taban: Orta Ölçek, N=15)")
    print("========================================================================")

    # 1. Lambda (yumuşatma katsayısı) taraması
    print("\n[1/4] Yumuşatma katsayısı (lambda) taraması...")
    lambdas = [0.0, 0.001, 0.01, 0.05, 0.1, 0.25, 0.5, 1.0]
    rows_lam: list[dict[str, Any]] = []
    for lam in lambdas:
        nlp = RobotTrajectoryNLP(base_model, NLPConfig(lambda_smooth=lam))
        res = solve_slsqp_simultaneous(nlp, base_scenario)
        row = _extract_row("lambda", lam, res)
        rows_lam.append(row)
        print(
            f"  lambda={lam:<5} | RMSE={row['rmse_error_mm']:6.2f} mm | "
            f"Hareket={row['total_joint_move_deg']:6.1f}° | Süre={row['runtime_ms']:6.2f} ms"
        )
    df_lam = pd.DataFrame(rows_lam)
    df_lam.to_csv(RESULTS_DIR / "sensitivity_lambda.csv", index=False)

    # 2. Eklem açı limitlerinin daraltılması
    print("\n[2/4] Eklem açı limitlerinin daraltılması (limit_scale)...")
    scales = [1.00, 0.90, 0.80, 0.70, 0.60, 0.50]
    rows_lim: list[dict[str, Any]] = []
    for sc in scales:
        tight_model = KukaArmKinematics(limit_scale=sc)
        nlp = RobotTrajectoryNLP(tight_model, NLPConfig())
        # Aynı hedef yörüngeyi daha dar eklem sınırlarıyla çöz
        res = solve_slsqp_simultaneous(nlp, base_scenario)
        # Sınırda aktif olan (tolerans 0.5°) eklem oranı
        deg = np.rad2deg(res.thetas_rad)
        lo = tight_model.bounds_deg[:, 0][None, :]
        hi = tight_model.bounds_deg[:, 1][None, :]
        active_bound_pct = float(np.mean((deg <= lo + 0.5) | (deg >= hi - 0.5)) * 100.0)
        row = _extract_row("limit_scale", sc, res)
        row["active_bound_pct"] = active_bound_pct
        rows_lim.append(row)
        print(
            f"  limit_scale={sc:.2f} | RMSE={row['rmse_error_mm']:6.2f} mm | "
            f"Aktif sınır={active_bound_pct:5.1f}% | Süre={row['runtime_ms']:6.2f} ms"
        )
    df_lim = pd.DataFrame(rows_lim)
    df_lim.to_csv(RESULTS_DIR / "sensitivity_limits.csv", index=False)

    # 3. Hedef nokta sayısı (N) artışı (ölçeklenebilirlik)
    print("\n[3/4] Hedef nokta sayısı (N) ölçeklenebilirlik taraması...")
    point_counts = [5, 10, 15, 20, 30, 40, 50]
    rows_n: list[dict[str, Any]] = []
    nlp_base = RobotTrajectoryNLP(base_model, NLPConfig())
    for n_pts in point_counts:
        scen = generate_trajectory(base_model, n_points=n_pts, name=f"N{n_pts}", seed=seed)
        res = solve_slsqp_simultaneous(nlp_base, scen, maxiter=400)
        row = _extract_row("n_points", n_pts, res)
        row["n_vars"] = 3 * n_pts
        rows_n.append(row)
        print(
            f"  N={n_pts:<2} ({3*n_pts:3d} değ.) | RMSE={row['rmse_error_mm']:6.2f} mm | "
            f"İter={row['iterations']:3d} | Süre={row['runtime_ms']:7.2f} ms"
        )
    df_n = pd.DataFrame(rows_n)
    df_n.to_csv(RESULTS_DIR / "sensitivity_num_points.csv", index=False)

    # 4. Zemin / çalışma masası güvenlik yüksekliği (z_min) taraması
    print("\n[4/4] Zemin güvenlik yüksekliği (z_min) taraması...")
    z_mins = [0.45, 0.55, 0.65, 0.75, 0.85]
    rows_z: list[dict[str, Any]] = []
    for zm in z_mins:
        nlp = RobotTrajectoryNLP(base_model, NLPConfig(z_min=zm))
        res = solve_slsqp_simultaneous(nlp, base_scenario)
        row = _extract_row("z_min_m", zm, res)
        rows_z.append(row)
        print(
            f"  z_min={zm:.2f} m | RMSE={row['rmse_error_mm']:6.2f} mm | "
            f"Gerçekleşen min_z={row['min_z_m']:.4f} m | Süre={row['runtime_ms']:6.2f} ms"
        )
    df_z = pd.DataFrame(rows_z)
    df_z.to_csv(RESULTS_DIR / "sensitivity_zmin.csv", index=False)

    print(f"\nTüm duyarlılık CSV'leri {RESULTS_DIR} klasörüne kaydedildi.")
    return {
        "lambda": df_lam,
        "limits": df_lim,
        "num_points": df_n,
        "zmin": df_z,
    }


if __name__ == "__main__":
    run_sensitivity_analyses()

"""
3 ölçekli (Küçük: N=5, Orta: N=15, Büyük: N=30) karşılaştırmalı deney script'i.

Her ölçekte şu 4 yöntem aynı hedef yörünge ve kısıtlar altında çalıştırılır:
  - `SLSQP_Eszamanli` (deterministik, 3N değişken)
  - `SLSQP_Ardisik`   (deterministik, nokta bazlı 3-D)
  - `Standart_IK`     (deterministik referans: PyBullet IK veya DLS-IK)
  - `DE_Stokastik`    (stokastik, 30 bağımsız çalıştırma -> ort, std, en iyi, en kötü)

Çıktılar (`optimization_homework/results/`):
  - `benchmark_summary.csv`
  - `de_runs_raw.csv`
  - `convergence_history.csv`
  - `trajectories_kucuk.csv`, `trajectories_orta.csv`, `trajectories_buyuk.csv`
"""

from __future__ import annotations

import argparse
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
    SCALE_POINT_COUNTS,
    ScaleName,
    generate_scenario,
)
from robot_model import KukaArmKinematics  # noqa: E402
from solvers import (  # noqa: E402
    SolverResult,
    solve_de_multirun,
    solve_slsqp_sequential,
    solve_slsqp_simultaneous,
    solve_standard_ik,
)

SCALES: tuple[ScaleName, ...] = ("kucuk", "orta", "buyuk")


def _pad_and_stats(curves: list[list[float]]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    max_len = max(len(c) for c in curves)
    mat = np.zeros((len(curves), max_len), dtype=np.float64)
    for i, c in enumerate(curves):
        arr = np.asarray(c, dtype=np.float64)
        mat[i, : len(arr)] = arr
        if len(arr) < max_len:
            mat[i, len(arr) :] = arr[-1]
    return (
        np.mean(mat, axis=0),
        np.std(mat, axis=0, ddof=1) if len(curves) > 1 else np.zeros(max_len),
        np.min(mat, axis=0),
        np.max(mat, axis=0),
    )


def _trajectory_rows(
    model: KukaArmKinematics,
    scale: str,
    method: str,
    targets: np.ndarray,
    thetas_rad: np.ndarray,
) -> list[dict[str, Any]]:
    achieved = model.forward_kinematics_batch(thetas_rad)
    deg = np.rad2deg(thetas_rad)
    errs_mm = np.linalg.norm(achieved - targets, axis=1) * 1000.0
    rows: list[dict[str, Any]] = []
    for k in range(targets.shape[0]):
        rows.append(
            {
                "scale": scale,
                "method": method,
                "waypoint": k,
                "target_x_m": float(targets[k, 0]),
                "target_y_m": float(targets[k, 1]),
                "target_z_m": float(targets[k, 2]),
                "ee_x_m": float(achieved[k, 0]),
                "ee_y_m": float(achieved[k, 1]),
                "ee_z_m": float(achieved[k, 2]),
                "error_mm": float(errs_mm[k]),
                "shoulder_yaw_deg": float(deg[k, 0]),
                "shoulder_pitch_deg": float(deg[k, 1]),
                "elbow_pitch_deg": float(deg[k, 2]),
            }
        )
    return rows


def _summary_row_det(scale: ScaleName, res: SolverResult) -> dict[str, Any]:
    n = SCALE_POINT_COUNTS[scale]
    m = res.metrics
    return {
        "scale": scale,
        "n_points": n,
        "n_vars": 3 * n,
        "method": res.method,
        "n_runs": 1,
        "objective_mean": m["objective"],
        "objective_std": 0.0,
        "objective_best": m["objective"],
        "objective_worst": m["objective"],
        "objective_median": m["objective"],
        "rmse_error_mm_mean": m["rmse_error_mm"],
        "rmse_error_mm_std": 0.0,
        "rmse_error_mm_best": m["rmse_error_mm"],
        "rmse_error_mm_worst": m["rmse_error_mm"],
        "mean_error_mm": m["mean_error_mm"],
        "max_error_mm": m["max_error_mm"],
        "total_joint_move_deg": m["total_joint_move_deg"],
        "max_step_deg": m["max_step_deg"],
        "max_violation_mm": m["max_violation_mm"],
        "min_z_m": m["min_z_m"],
        "max_r_m": m["max_r_m"],
        "runtime_ms_mean": res.runtime_ms,
        "runtime_ms_std": 0.0,
        "iterations_mean": float(res.iterations),
        "nfev_mean": float(res.nfev),
        "success_rate": 1.0 if res.success else 0.0,
        "note": res.note,
    }


def run_all_experiments(
    de_runs: int = 30,
    de_maxiter: int = 100,
    de_popsize: int = 12,
    cfg: NLPConfig = NLPConfig(),
    seed: int = 42,
) -> pd.DataFrame:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    model = KukaArmKinematics(limit_scale=1.0)
    nlp = RobotTrajectoryNLP(model=model, cfg=cfg)

    summary_rows: list[dict[str, Any]] = []
    de_raw_rows: list[dict[str, Any]] = []
    conv_rows: list[dict[str, Any]] = []

    print("========================================================================")
    print("  3 ÖLÇEKLİ KARŞILAŞTIRMALI DENEYSEL ÇALIŞMA")
    print(f"  lambda={cfg.lambda_smooth}, z_min={cfg.z_min} m, r_max={cfg.r_max} m, DE runs={de_runs}")
    print("========================================================================")

    for scale in SCALES:
        scenario = generate_scenario(model, scale, seed=seed)
        n = scenario.targets.shape[0]
        print(f"\n>>> Ölçek: {scale.upper()} (N={n}, {3*n} değişken) — {scenario.description}")

        # 1. Deterministik çözücüler
        res_sim = solve_slsqp_simultaneous(nlp, scenario)
        res_seq = solve_slsqp_sequential(nlp, scenario)
        res_ik = solve_standard_ik(nlp, scenario)

        for res in (res_sim, res_seq, res_ik):
            summary_rows.append(_summary_row_det(scale, res))
            print(
                f"  {res.method:<16} | J={res.metrics['objective']:.6f} | "
                f"RMSE={res.metrics['rmse_error_mm']:6.2f} mm | "
                f"Hareket={res.metrics['total_joint_move_deg']:6.1f}° | "
                f"İhlal={res.metrics['max_violation_mm']:6.2f} mm | "
                f"Süre={res.runtime_ms:7.2f} ms"
            )

        # Yakınsama geçmişleri (SLSQP)
        for res in (res_sim, res_seq):
            for it, val in enumerate(res.convergence):
                conv_rows.append(
                    {
                        "scale": scale,
                        "method": res.method,
                        "iteration": it,
                        "obj_mean": val,
                        "obj_std": 0.0,
                        "obj_best": val,
                        "obj_worst": val,
                    }
                )

        # 2. Stokastik Differential Evolution (30 bağımsız çalıştırma)
        print(f"  DE_Stokastik     | {de_runs} bağımsız çalıştırma yürütülüyor...", flush=True)
        de_results = solve_de_multirun(
            nlp=nlp,
            scenario=scenario,
            n_runs=de_runs,
            maxiter=de_maxiter,
            popsize=de_popsize,
        )

        objs = np.array([r.metrics["objective"] for r in de_results], dtype=np.float64)
        rmses = np.array([r.metrics["rmse_error_mm"] for r in de_results], dtype=np.float64)
        times = np.array([r.runtime_ms for r in de_results], dtype=np.float64)
        moves = np.array([r.metrics["total_joint_move_deg"] for r in de_results], dtype=np.float64)
        viols = np.array([r.metrics["max_violation_mm"] for r in de_results], dtype=np.float64)
        ddof = 1 if de_runs > 1 else 0

        best_idx = int(np.argmin(objs))
        best_de = de_results[best_idx]

        for run_id, r in enumerate(de_results):
            de_raw_rows.append(
                {
                    "scale": scale,
                    "run_id": run_id,
                    "objective": r.metrics["objective"],
                    "rmse_error_mm": r.metrics["rmse_error_mm"],
                    "mean_error_mm": r.metrics["mean_error_mm"],
                    "max_error_mm": r.metrics["max_error_mm"],
                    "total_joint_move_deg": r.metrics["total_joint_move_deg"],
                    "max_violation_mm": r.metrics["max_violation_mm"],
                    "runtime_ms": r.runtime_ms,
                    "iterations": r.iterations,
                    "nfev": r.nfev,
                    "success": r.success,
                }
            )

        summary_rows.append(
            {
                "scale": scale,
                "n_points": n,
                "n_vars": 3 * n,
                "method": "DE_Stokastik",
                "n_runs": de_runs,
                "objective_mean": float(np.mean(objs)),
                "objective_std": float(np.std(objs, ddof=ddof)),
                "objective_best": float(np.min(objs)),
                "objective_worst": float(np.max(objs)),
                "objective_median": float(np.median(objs)),
                "rmse_error_mm_mean": float(np.mean(rmses)),
                "rmse_error_mm_std": float(np.std(rmses, ddof=ddof)),
                "rmse_error_mm_best": float(np.min(rmses)),
                "rmse_error_mm_worst": float(np.max(rmses)),
                "mean_error_mm": float(np.mean([r.metrics["mean_error_mm"] for r in de_results])),
                "max_error_mm": float(np.mean([r.metrics["max_error_mm"] for r in de_results])),
                "total_joint_move_deg": float(np.mean(moves)),
                "max_step_deg": float(np.mean([r.metrics["max_step_deg"] for r in de_results])),
                "max_violation_mm": float(np.max(viols)),
                "min_z_m": float(np.min([r.metrics["min_z_m"] for r in de_results])),
                "max_r_m": float(np.max([r.metrics["max_r_m"] for r in de_results])),
                "runtime_ms_mean": float(np.mean(times)),
                "runtime_ms_std": float(np.std(times, ddof=ddof)),
                "iterations_mean": float(np.mean([r.iterations for r in de_results])),
                "nfev_mean": float(np.mean([r.nfev for r in de_results])),
                "success_rate": float(np.mean([1.0 if r.success else 0.0 for r in de_results])),
                "note": f"30 çalıştırma özeti (maxiter={de_maxiter}, popsize={de_popsize}, en iyi seed={best_idx})",
            }
        )
        print(
            f"  DE_Stokastik     | J_ort={np.mean(objs):.6f} ± {np.std(objs, ddof=ddof):.6f} "
            f"(en iyi={np.min(objs):.6f}, en kötü={np.max(objs):.6f}) | "
            f"RMSE_ort={np.mean(rmses):6.2f} mm | "
            f"Süre_ort={np.mean(times):7.2f} ms"
        )

        # DE yakınsama istatistikleri
        de_mean, de_std, de_best, de_worst = _pad_and_stats([r.convergence for r in de_results])
        for it in range(len(de_mean)):
            conv_rows.append(
                {
                    "scale": scale,
                    "method": "DE_Stokastik",
                    "iteration": it,
                    "obj_mean": float(de_mean[it]),
                    "obj_std": float(de_std[it]),
                    "obj_best": float(de_best[it]),
                    "obj_worst": float(de_worst[it]),
                }
            )

        # Yörünge kayıtları (DE için en iyi çalıştırma kaydedilir)
        traj_rows: list[dict[str, Any]] = []
        for method_name, thetas in (
            ("SLSQP_Eszamanli", res_sim.thetas_rad),
            ("SLSQP_Ardisik", res_seq.thetas_rad),
            ("Standart_IK", res_ik.thetas_rad),
            ("DE_Stokastik_EnIyi", best_de.thetas_rad),
        ):
            traj_rows.extend(_trajectory_rows(model, scale, method_name, scenario.targets, thetas))
        pd.DataFrame(traj_rows).to_csv(RESULTS_DIR / f"trajectories_{scale}.csv", index=False)

    df_summary = pd.DataFrame(summary_rows)
    df_summary.to_csv(RESULTS_DIR / "benchmark_summary.csv", index=False)
    pd.DataFrame(de_raw_rows).to_csv(RESULTS_DIR / "de_runs_raw.csv", index=False)
    pd.DataFrame(conv_rows).to_csv(RESULTS_DIR / "convergence_history.csv", index=False)

    print(f"\nKaydedildi: {RESULTS_DIR / 'benchmark_summary.csv'}")
    print(f"Kaydedildi: {RESULTS_DIR / 'de_runs_raw.csv'}")
    print(f"Kaydedildi: {RESULTS_DIR / 'convergence_history.csv'}")
    return df_summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="3 ölçekli NLP karşılaştırma deneyleri")
    parser.add_argument("--de-runs", type=int, default=30, help="DE bağımsız çalıştırma sayısı (varsayılan: 30)")
    parser.add_argument("--de-maxiter", type=int, default=100, help="DE maksimum iterasyon (varsayılan: 100)")
    parser.add_argument("--de-popsize", type=int, default=12, help="DE popülasyon çarpanı (varsayılan: 12)")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_all_experiments(
        de_runs=args.de_runs,
        de_maxiter=args.de_maxiter,
        de_popsize=args.de_popsize,
    )

"""
Ek doğrulama: `SLSQP_Eszamanli` çözümünün KKT artığı ve çoklu başlangıç testi.

Problem konveks olmadığı için tek bir SLSQP çalıştırması küresel optimumu
kanıtlamaz. Bu script her ölçekte:
  1. Raporlanan çözümde (başlangıç: theta_0) aktif kısıtların Lagrange
     çarpanlarını negatif olmayan en küçük karelerle hesaplar ve KKT
     durağanlık artığını ||grad J - A^T mu||_inf ölçer.
  2. Aynı NLP'yi 29 rastgele başlangıçtan daha çözer ve bulunan yerel
     minimumları raporlanan çözümle karşılaştırır.

Çıktılar: results/kkt_check.csv, results/multistart_runs.csv
Kullanım (proje kök dizininden): python optimization_homework/kkt_multistart_check.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import lsq_linear, minimize

HOMEWORK_DIR = Path(__file__).resolve().parent
RESULTS_DIR = HOMEWORK_DIR / "results"
if str(HOMEWORK_DIR) not in sys.path:
    sys.path.insert(0, str(HOMEWORK_DIR))

from nlp_model import RobotTrajectoryNLP, generate_scenario  # noqa: E402
from robot_model import KukaArmKinematics  # noqa: E402

N_STARTS = 30
ACTIVE_TOL = 1e-6


def main() -> None:
    model = KukaArmKinematics()
    nlp = RobotTrajectoryNLP(model)
    rng = np.random.default_rng(1)
    kkt_rows, run_rows = [], []

    for scale in ("kucuk", "orta", "buyuk"):
        sc = generate_scenario(model, scale)
        n = len(sc.targets)
        lo, hi = np.tile(model.bounds_rad[:, 0], n), np.tile(model.bounds_rad[:, 1], n)

        def objective(x: np.ndarray) -> tuple[float, np.ndarray]:
            return nlp.trajectory_objective_and_grad(x, sc.targets, sc.theta_init_rad)

        for start in range(N_STARTS):
            # start = 0: raporlanan deneydeki başlangıç; diğerleri rastgele
            x0 = np.tile(sc.theta_init_rad, n) if start == 0 else rng.uniform(lo, hi)
            res = minimize(
                objective, x0, jac=True, method="SLSQP", bounds=list(zip(lo, hi)),
                constraints={
                    "type": "ineq",
                    "fun": lambda x: nlp.trajectory_constraints(x, n),
                    "jac": lambda x: nlp.trajectory_constraints_jac(x, n),
                },
                options={"maxiter": 500, "ftol": 1e-9},
            )
            g = nlp.trajectory_constraints(res.x, n)
            ok = bool(res.success and g.min() > -ACTIVE_TOL)
            run_rows.append({"scale": scale, "start": start, "objective": res.fun, "converged_feasible": ok})

            if start == 0:
                eye = np.eye(3 * n)
                active = np.vstack([
                    nlp.trajectory_constraints_jac(res.x, n)[g < ACTIVE_TOL],
                    eye[res.x - lo < ACTIVE_TOL],
                    -eye[hi - res.x < ACTIVE_TOL],
                ])
                grad = objective(res.x)[1]
                mu = lsq_linear(active.T, grad, (0, np.inf)).x
                kkt_rows.append({
                    "scale": scale, "objective": res.fun, "n_active": len(active),
                    "kkt_residual_inf": float(np.abs(active.T @ mu - grad).max()),
                    "min_multiplier": float(mu.min()), "max_multiplier": float(mu.max()),
                })

    runs = pd.DataFrame(run_rows)
    kkt = pd.DataFrame(kkt_rows)
    for i, row in kkt.iterrows():
        v = runs[(runs.scale == row.scale) & runs.converged_feasible].objective
        kkt.loc[i, "starts_converged"] = len(v)
        kkt.loc[i, "starts_same_solution"] = int((abs(v - row.objective) < 1e-4).sum())
        kkt.loc[i, "best_objective_all_starts"] = v.min()
        kkt.loc[i, "worst_objective_all_starts"] = v.max()
    runs.to_csv(RESULTS_DIR / "multistart_runs.csv", index=False)
    kkt.to_csv(RESULTS_DIR / "kkt_check.csv", index=False)
    print(kkt.to_string(index=False))


if __name__ == "__main__":
    main()

"""
Optimizasyon ödevinin tüm boru hattını tek komutla çalıştıran ana script:
  1. Kinematik model & PyBullet URDF eşlik doğrulaması (`robot_model.py`)
  2. Aşama 5: 2-DOF matematiksel doğrulama (`math_verification_2dof.py`)
  3. 3 ölçekli karşılaştırmalı deneyler (`run_experiments.py`, DE 30 çalıştırma)
  4. Duyarlılık ve senaryo analizleri (`sensitivity_analysis.py`)
  5. 300 DPI Türkçe görselleştirmeler (`visualize.py`)

Kullanım (proje kök dizininden):
    python optimization_homework/run_all.py
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

HOMEWORK_DIR = Path(__file__).resolve().parent
if str(HOMEWORK_DIR) not in sys.path:
    sys.path.insert(0, str(HOMEWORK_DIR))

from math_verification_2dof import run_verification  # noqa: E402
from robot_model import main as verify_robot_model  # noqa: E402
from run_experiments import run_all_experiments  # noqa: E402
from sensitivity_analysis import run_sensitivity_analyses  # noqa: E402
from visualize import generate_all_plots  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Tüm optimizasyon ödevi deneylerini çalıştır")
    parser.add_argument("--de-runs", type=int, default=30, help="DE bağımsız çalıştırma sayısı (varsayılan: 30)")
    parser.add_argument("--de-maxiter", type=int, default=100, help="DE maksimum iterasyon (varsayılan: 100)")
    parser.add_argument("--de-popsize", type=int, default=12, help="DE popülasyon çarpanı (varsayılan: 12)")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    t_start = time.perf_counter()

    verify_robot_model()
    print()
    run_verification(n_iters=3)
    print()
    run_all_experiments(
        de_runs=args.de_runs,
        de_maxiter=args.de_maxiter,
        de_popsize=args.de_popsize,
    )
    print()
    run_sensitivity_analyses()
    print()
    generate_all_plots()

    elapsed = time.perf_counter() - t_start
    print("\n========================================================================")
    print(f"  TÜM BORU HATTI BAŞARIYLA TAMAMLANDI (Toplam süre: {elapsed:.2f} sn)")
    print("========================================================================")


if __name__ == "__main__":
    main()

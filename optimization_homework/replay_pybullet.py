"""
Opsiyonel 3B PyBullet GUI oynatma script'i.

`results/trajectories_<scale>.csv` dosyasındaki optimize edilmiş eklem açılarını
mevcut `drivers/pybullet_driver.py` (`PyBulletDriver`) sınıfına doğrudan
`set_joint_angles()` üzerinden göndererek uçtan uca uyumluluğu görsel olarak gösterir.

Kullanım (proje kök dizininden):
    python optimization_homework/replay_pybullet.py --scale orta --method SLSQP_Eszamanli
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HOMEWORK_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = HOMEWORK_DIR.parent
for p in (str(PROJECT_ROOT), str(HOMEWORK_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import config  # noqa: E402
from drivers.pybullet_driver import PyBulletDriver  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Optimize edilmiş yörüngeyi PyBullet GUI'de oynat")
    parser.add_argument("--scale", choices=("kucuk", "orta", "buyuk"), default="orta")
    parser.add_argument(
        "--method",
        choices=("SLSQP_Eszamanli", "SLSQP_Ardisik", "Standart_IK", "DE_Stokastik_EnIyi"),
        default="SLSQP_Eszamanli",
    )
    parser.add_argument("--steps-between", type=int, default=20, help="İki nokta arası interpolasyon adımı")
    parser.add_argument("--delay", type=float, default=0.03, help="Her adım arası bekleme süresi (sn)")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    csv_path = HOMEWORK_DIR / "results" / f"trajectories_{args.scale}.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"Önce run_experiments.py çalıştırılmalıdır: {csv_path}")

    df = pd.read_csv(csv_path)
    sub = df[df["method"] == args.method].sort_values("waypoint").reset_index(drop=True)
    if sub.empty:
        raise ValueError(f"CSV içinde yöntem bulunamadı: {args.method}")

    print(f"[Replay] Ölçek={args.scale}, Yöntem={args.method}, Nokta={len(sub)}")
    print("[Replay] PyBullet penceresini kapatarak veya Ctrl+C ile çıkabilirsiniz.")

    import pybullet as p

    with PyBulletDriver(use_gui=True) as driver:
        # Hedef noktaları kırmızı/sarı çizgiyle sahneye çiz
        for i in range(len(sub) - 1):
            a = [sub.loc[i, "target_x_m"], sub.loc[i, "target_y_m"], sub.loc[i, "target_z_m"]]
            b = [sub.loc[i + 1, "target_x_m"], sub.loc[i + 1, "target_y_m"], sub.loc[i + 1, "target_z_m"]]
            p.addUserDebugLine(a, b, [1.0, 0.2, 0.2], lineWidth=3.0, physicsClientId=driver._client_id)

        cols = ["shoulder_yaw_deg", "shoulder_pitch_deg", "elbow_pitch_deg"]
        waypoints_deg = sub[cols].to_numpy(dtype=np.float64)
        gripper_deg = config.DEFAULT_SAFE_ANGLES["gripper"]

        while driver.is_connected():
            for i in range(len(waypoints_deg) - 1):
                if not driver.is_connected():
                    break
                start = waypoints_deg[i]
                end = waypoints_deg[i + 1]
                for alpha in np.linspace(0.0, 1.0, args.steps_between):
                    if not driver.is_connected():
                        break
                    cur = (1.0 - alpha) * start + alpha * end
                    driver.set_joint_angles(
                        {
                            "shoulder_yaw": float(cur[0]),
                            "shoulder_pitch": float(cur[1]),
                            "elbow_pitch": float(cur[2]),
                            "gripper": gripper_deg,
                        }
                    )
                    time.sleep(args.delay)
            time.sleep(0.5)


if __name__ == "__main__":
    main()

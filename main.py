"""
Kameradan İnsan Kol Hareketlerini Gerçek Zamanlı Takip Edip Taklit Eden
Robotik Kol — Ana Çalıştırma Dosyası.

Görevleri:
  1. ArmVisionTracker ile kameradan gerçek zamanlı 3B kol ve el verisi okur.
  2. ArmKinematicsFilter ile açıları hesaplar, EMA + deadband filtresi ve
     güvenli mekanik limitleri uygular.
  3. Aktif sürücüye (PyBullet simülasyonu veya Raspberry Pi donanımı)
     soyut arayüz (BaseRobotDriver) üzerinden açıları iletir.
  4. Kamera görüntüsü üzerine iskelet, ham/filtreli açılar ve FPS bilgilerini
     HUD (Head-Up Display) olarak çizer.
  5. 'q' tuşuyla (veya pencere kapatıldığında) tüm kaynakları temiz kapatır.
"""

from __future__ import annotations

import argparse
import time

import cv2
import numpy as np

import config
from drivers import BaseRobotDriver, create_driver
from kinematics_filter import ArmKinematicsFilter, KinematicsResult, clamp
from vision_tracker import ArmVisionTracker, TrackingData

WINDOW_TITLE: str = "Robotik Kol Takip Sistemi (HUD)"

# HUD üzerinde gösterilecek eklem etiketleri (OpenCV Hershey fontu ASCII uyumludur)
_HUD_JOINT_LABELS: tuple[tuple[str, str], ...] = (
    ("shoulder_yaw", "Omuz Yaw  "),
    ("shoulder_pitch", "Omuz Pitch"),
    ("elbow_pitch", "Dirsek    "),
    ("gripper", "Tutucu    "),
)


def draw_hud(
    frame: np.ndarray,
    kinematics: KinematicsResult,
    tracking: TrackingData,
    fps: float,
    mode: config.OperationMode,
) -> np.ndarray:
    """
    Kamera görüntüsünün üzerine yarı saydam bilgi paneli (HUD) çizer:
      - Aktif mod ve FPS
      - Kol / tutucu algılama ve occlusion durumu
      - Her eklem için Ham (Raw), Filtreli (EMA) açı değerleri ve çubuk göstergesi
    """
    h, w = frame.shape[:2]
    panel_w = min(370, w - 20)
    panel_h = 228

    # Yarı saydam koyu HUD arka planı
    overlay = frame.copy()
    cv2.rectangle(overlay, (10, 10), (10 + panel_w, 10 + panel_h), (20, 24, 30), -1)
    cv2.addWeighted(overlay, 0.72, frame, 0.28, 0.0, frame)
    cv2.rectangle(frame, (10, 10), (10 + panel_w, 10 + panel_h), (80, 190, 220), 1)

    font = cv2.FONT_HERSHEY_SIMPLEX

    # Üst satır: Mod ve FPS
    cv2.putText(
        frame,
        f"MOD: {mode.value}",
        (22, 34),
        font,
        0.55,
        (100, 230, 255),
        1,
        cv2.LINE_AA,
    )
    fps_color = (80, 240, 120) if fps >= 20.0 else (0, 200, 255)
    cv2.putText(
        frame,
        f"FPS: {fps:4.1f}",
        (panel_w - 86, 34),
        font,
        0.55,
        fps_color,
        1,
        cv2.LINE_AA,
    )

    # Durum rozetleri (Occlusion uyarısı dahil)
    arm_status = (
        f"KOL: AKTIF (vis:{tracking.arm_visibility:.2f})"
        if kinematics.arm_detected
        else "KOL: KAYIP (Son Guvenli Aci)"
    )
    arm_color = (80, 240, 120) if kinematics.arm_detected else (0, 140, 255)
    cv2.putText(frame, arm_status, (22, 58), font, 0.45, arm_color, 1, cv2.LINE_AA)

    grip_status = "TUTUCU: AKTIF" if kinematics.gripper_detected else "TUTUCU: SABIT"
    grip_color = (80, 240, 120) if kinematics.gripper_detected else (0, 180, 255)
    cv2.putText(frame, grip_status, (22, 78), font, 0.45, grip_color, 1, cv2.LINE_AA)

    if kinematics.yaw_locked and kinematics.arm_detected:
        cv2.putText(
            frame,
            "[YAW KILITLI]",
            (185, 78),
            font,
            0.42,
            (120, 220, 255),
            1,
            cv2.LINE_AA,
        )

    # Tablo başlığı
    cv2.line(frame, (20, 90), (panel_w, 90), (70, 80, 95), 1)
    cv2.putText(
        frame,
        "Eklem        Ham     Filtre   Seviye",
        (22, 108),
        font,
        0.42,
        (190, 200, 210),
        1,
        cv2.LINE_AA,
    )

    # Eklem açıları (Ham ve EMA Filtreli) + görsel çubuk
    y_cursor = 132
    bar_x = 262
    bar_w = max(50, panel_w - bar_x - 4)
    bar_h = 10

    for joint_key, label in _HUD_JOINT_LABELS:
        raw_val = kinematics.raw_angles[joint_key]
        filt_val = kinematics.filtered_angles[joint_key]
        low, high = config.JOINT_LIMITS[joint_key]
        norm = clamp((filt_val - low) / max(1e-6, high - low), 0.0, 1.0)

        text = f"{label} {raw_val:6.1f}  {filt_val:6.1f}"
        cv2.putText(
            frame, text, (22, y_cursor), font, 0.44, (240, 245, 250), 1, cv2.LINE_AA
        )

        # Çubuk arka planı ve doluluk oranı
        cv2.rectangle(
            frame,
            (bar_x, y_cursor - bar_h),
            (bar_x + bar_w, y_cursor),
            (55, 62, 72),
            -1,
        )
        fill_w = int(bar_w * norm)
        bar_color = (0, 220, 160) if joint_key != "gripper" else (80, 200, 255)
        cv2.rectangle(
            frame,
            (bar_x, y_cursor - bar_h),
            (bar_x + fill_w, y_cursor),
            bar_color,
            -1,
        )
        y_cursor += 24

    # Alt kısayol bilgisi
    cv2.putText(
        frame,
        "[Q] Cikis   [R] Guvenli Pozisyona Sifirla",
        (22, 10 + panel_h - 8),
        font,
        0.40,
        (170, 180, 190),
        1,
        cv2.LINE_AA,
    )
    return frame


def parse_args() -> argparse.Namespace:
    """İsteğe bağlı komut satırı argümanlarını ayrıştırır."""
    parser = argparse.ArgumentParser(
        description="Kameradan İnsan Kol Hareketlerini Taklit Eden Robotik Kol"
    )
    parser.add_argument(
        "--mode",
        type=str,
        choices=[m.value.lower() for m in config.OperationMode],
        default=config.ACTIVE_MODE.value.lower(),
        help="Çalışma modu (varsayılan: config.py içindeki ACTIVE_MODE)",
    )
    return parser.parse_args()


def main() -> None:
    """Ana takip, kinematik filtreleme ve sürücü aktarım döngüsü."""
    args = parse_args()
    active_mode = config.OperationMode(args.mode.upper())

    print("============================================================")
    print("  İnsan Kol Hareketi Takip ve Robotik Kol Kontrol Sistemi")
    print(f"  Aktif Mod : {active_mode.value}")
    print(f"  Takip Kolu: {config.TRACKED_ARM}")
    print("  Çıkış için kamera penceresinde 'q' tuşuna basın.")
    print("============================================================")

    tracker: ArmVisionTracker | None = None
    driver: BaseRobotDriver | None = None
    kinematics = ArmKinematicsFilter()

    try:
        driver = create_driver(active_mode)
        tracker = ArmVisionTracker()

        # Başlangıçta robotu güvenli bekleme açısına al
        driver.set_joint_angles(kinematics.last_safe_angles)

        prev_time = time.perf_counter()
        fps_smoothed = 0.0
        consecutive_read_failures = 0

        while True:
            # PyBullet GUI penceresi kullanıcı tarafından kapatıldıysa döngüden çık
            if not driver.is_connected():
                print("[Main] Sürücü bağlantısı sonlandı, program kapatılıyor.")
                break

            tracking = tracker.read_and_track()
            if tracking is None:
                consecutive_read_failures += 1
                if consecutive_read_failures >= 30:
                    print("[Main] Kameradan art arda kare okunamadı, çıkılıyor.")
                    break
                continue
            consecutive_read_failures = 0

            # 3B kinematik açı hesabı + EMA filtresi + deadband + güvenli clamping
            kin_result = kinematics.update(
                shoulder=tracking.shoulder,
                elbow=tracking.elbow,
                wrist=tracking.wrist,
                gripper_openness=tracking.gripper_openness,
            )

            # Filtrelenmiş güvenli açıları seçili sürücüye (PyBullet / RPi) aktar
            driver.set_joint_angles(kin_result.filtered_angles)

            # Anlık FPS hesabı (yumuşatılmış)
            now = time.perf_counter()
            dt = max(1e-6, now - prev_time)
            prev_time = now
            instant_fps = 1.0 / dt
            fps_smoothed = (
                instant_fps
                if fps_smoothed == 0.0
                else 0.85 * fps_smoothed + 0.15 * instant_fps
            )

            # HUD çizimi ve görüntüleme
            hud_frame = draw_hud(
                frame=tracking.frame,
                kinematics=kin_result,
                tracking=tracking,
                fps=fps_smoothed,
                mode=active_mode,
            )
            cv2.imshow(WINDOW_TITLE, hud_frame)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):  # 'q' veya ESC ile temiz çıkış
                print("[Main] Kullanıcı çıkış komutu verdi.")
                break
            if key in (ord("r"), ord("R")):      # 'r' ile güvenli pozisyona sıfırla
                kinematics.reset()
                driver.set_joint_angles(kinematics.last_safe_angles)
                print("[Main] Filtre ve robot güvenli başlangıç pozisyonuna sıfırlandı.")

    except KeyboardInterrupt:
        print("\n[Main] Klavye kesmesi (Ctrl+C) alındı, kapatılıyor...")
    finally:
        # Tüm donanım, kamera, simülasyon ve pencere kaynaklarını temiz serbest bırak
        if tracker is not None:
            tracker.close()
        if driver is not None:
            driver.close()
        cv2.destroyAllWindows()
        print("[Main] Tüm kaynaklar temiz biçimde kapatıldı.")


if __name__ == "__main__":
    main()

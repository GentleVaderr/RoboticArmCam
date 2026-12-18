"""
Raspberry Pi + PCA9685 (16-Kanal I2C PWM Sürücü) Donanım Sürücüsü (Taslak / Stub).

Fiziksel donanım (Raspberry Pi + PCA9685 + 3B baskı robotik kol + servolar)
kurulduğunda `config.py` içindeki `ACTIVE_MODE = OperationMode.HARDWARE`
yapılarak ana koda (main.py) dokunmadan doğrudan bu sürücüye geçilebilir.

Not:
  - Raspberry Pi üzerinde `adafruit-circuitpython-servokit` kuruluysa gerçek
    I2C/PWM sinyalleri üretilir.
  - Bilgisayarda (donanım yokken) test edilirse otomatik olarak kuru çalışma
    (dry-run stub) moduna geçer ve gönderilecek servo açılarını konsola yazar.
"""

from __future__ import annotations

import time
from typing import Any

import config
from drivers.base_driver import BaseRobotDriver
from kinematics_filter import clamp


class RPiDriver(BaseRobotDriver):
    """Raspberry Pi + PCA9685 (adafruit_servokit) servo kontrol sürücüsü."""

    def __init__(
        self,
        hw_config: config.RPiConfig = config.RPI_CONFIG,
        dry_run: bool | None = None,
    ) -> None:
        self._cfg = hw_config
        self._kit: Any = None
        self._dry_run: bool = False
        self._last_log_time: float = 0.0
        self._closed: bool = False

        if dry_run is True:
            self._dry_run = True
            print("[RPiDriver] Kuru çalışma (dry-run stub) modunda başlatıldı.")
            return

        # Raspberry Pi donanım kütüphanesini yüklemeyi dene
        try:
            from adafruit_servokit import ServoKit  # type: ignore[import-not-found]

            self._kit = ServoKit(
                channels=self._cfg.i2c_channels,
                address=self._cfg.i2c_address,
                frequency=self._cfg.pwm_frequency_hz,
            )
            self._configure_servos()
            print(
                f"[RPiDriver] PCA9685 (0x{self._cfg.i2c_address:02X}, "
                f"{self._cfg.pwm_frequency_hz} Hz) başarıyla başlatıldı."
            )
        except Exception as exc:
            if dry_run is False:
                raise RuntimeError(
                    "PCA9685 / adafruit_servokit başlatılamadı. Raspberry Pi "
                    "I2C ayarlarını ve paket kurulumunu kontrol edin."
                ) from exc

            # Donanım henüz takılı değilse geliştirme ortamında çökmeden stub olarak çalış
            self._dry_run = True
            print(
                f"[RPiDriver] Donanım/kütüphane bulunamadı ({exc}). "
                "Taslak (dry-run) modunda devam ediliyor."
            )

    def _configure_servos(self) -> None:
        """Her servo kanalı için hareket aralığı ve PWM darbe genişliklerini ayarlar."""
        if self._kit is None:
            return

        for joint_name, servo_cfg in self._cfg.servo_mapping.items():
            servo = self._kit.servo[servo_cfg.channel]
            servo.actuation_range = servo_cfg.actuation_range
            servo.set_pulse_width_range(
                servo_cfg.min_pulse_us, servo_cfg.max_pulse_us
            )
            # Güvenli başlangıç açısına al
            default_human_deg = config.DEFAULT_SAFE_ANGLES.get(joint_name, 0.0)
            servo.angle = self._map_human_to_servo_deg(servo_cfg, default_human_deg)

    @staticmethod
    def _map_human_to_servo_deg(
        servo_cfg: config.ServoChannelMap, human_deg: float
    ) -> float:
        """İnsan eklem açısını servo güvenlik sınırları içindeki fiziksel açıya çevirir."""
        raw_servo_deg = (
            servo_cfg.offset_deg + servo_cfg.direction * servo_cfg.scale * human_deg
        )
        return clamp(raw_servo_deg, servo_cfg.min_servo_deg, servo_cfg.max_servo_deg)

    def set_joint_angles(self, angles_dict: dict[str, float]) -> None:
        """
        Filtrelenmiş insan açılarını PCA9685 servo kanallarına aktarır.
        Kuru çalışma (dry-run) modunda saniyede ~2 kez özet çıktı üretir.
        """
        if self._closed:
            return

        computed_targets: dict[str, tuple[int, float]] = {}
        for joint_name, human_deg in angles_dict.items():
            servo_cfg = self._cfg.servo_mapping.get(joint_name)
            if servo_cfg is None:
                continue

            servo_deg = self._map_human_to_servo_deg(servo_cfg, human_deg)
            computed_targets[joint_name] = (servo_cfg.channel, servo_deg)

            if not self._dry_run and self._kit is not None:
                self._kit.servo[servo_cfg.channel].angle = servo_deg

        if self._dry_run:
            now = time.monotonic()
            if now - self._last_log_time >= 0.5:
                self._last_log_time = now
                summary = ", ".join(
                    f"{name}[CH{ch}]={deg:5.1f}°"
                    for name, (ch, deg) in computed_targets.items()
                )
                print(f"[RPiDriver DRY-RUN] {summary}")

    def close(self) -> None:
        """
        Çıkışta servoları güvenli park pozisyonuna getirir ve aşırı ısınmayı
        önlemek için PWM sinyalini keser (serbest bırakır).
        """
        if self._closed:
            return

        if not self._dry_run and self._kit is not None:
            for joint_name, servo_cfg in self._cfg.servo_mapping.items():
                try:
                    park_deg = self._map_human_to_servo_deg(
                        servo_cfg, config.DEFAULT_SAFE_ANGLES.get(joint_name, 0.0)
                    )
                    self._kit.servo[servo_cfg.channel].angle = park_deg
                except Exception:
                    pass
            time.sleep(0.3)
            for servo_cfg in self._cfg.servo_mapping.values():
                try:
                    # angle = None -> PCA9685 PWM çıkışını kapatarak torku bırakır
                    self._kit.servo[servo_cfg.channel].angle = None
                except Exception:
                    pass

        self._closed = True
        print("[RPiDriver] Sürücü güvenli biçimde kapatıldı.")

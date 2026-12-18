"""
Robotik kol sürücü paketi.

Ana uygulama (main.py), somut sürücü sınıflarını doğrudan bilmek zorunda
olmadan `create_driver()` fabrikası aracılığıyla aktif sürücüyü oluşturur.
"""

from __future__ import annotations

from config import ACTIVE_MODE, OperationMode
from drivers.base_driver import BaseRobotDriver


def create_driver(mode: OperationMode = ACTIVE_MODE) -> BaseRobotDriver:
    """
    Seçili çalışma moduna göre ilgili robotik kol sürücüsünü oluşturur.

    Lazy import (gecikmeli içe aktarma) kullanılır; böylece Raspberry Pi
    üzerinde PyBullet kurulu olmasa da, ya da PC üzerinde adafruit-servokit
    kurulu olmasa da yalnızca seçili sürücünün bağımlılığı yüklenir.
    """
    if mode == OperationMode.SIMULATION:
        from drivers.pybullet_driver import PyBulletDriver

        return PyBulletDriver()

    if mode == OperationMode.HARDWARE:
        from drivers.rpi_driver import RPiDriver

        return RPiDriver()

    raise ValueError(f"Desteklenmeyen çalışma modu: {mode}")


__all__ = ["BaseRobotDriver", "create_driver"]

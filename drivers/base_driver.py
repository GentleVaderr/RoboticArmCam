"""
Tüm robotik kol sürücülerinin (simülasyon veya fiziksel donanım) miras
alacağı soyut temel sınıf (Abstract Base Class).

Bu arayüz sayesinde main.py yalnızca soyut metotlarla konuşur; PyBullet
simülasyonundan Raspberry Pi donanımına geçişte ana kodda değişiklik gerekmez.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from types import TracebackType


class BaseRobotDriver(ABC):
    """Robotik kol sürücüleri için ortak soyut arayüz."""

    @abstractmethod
    def set_joint_angles(self, angles_dict: dict[str, float]) -> None:
        """
        Derece cinsinden filtrelenmiş eklem açılarını robotik kola aktarır.

        Args:
            angles_dict: Beklenen anahtarlar:
                - "shoulder_yaw"   (derece)
                - "shoulder_pitch" (derece)
                - "elbow_pitch"    (derece)
                - "gripper"        (derece)
        """

    @abstractmethod
    def close(self) -> None:
        """Sürücüye ait simülasyon bağlantısını veya donanım kaynaklarını kapatır."""

    def is_connected(self) -> bool:
        """Sürücü bağlantısının hâlâ aktif olup olmadığını döndürür."""
        return True

    def __enter__(self) -> BaseRobotDriver:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        self.close()

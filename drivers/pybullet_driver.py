"""
PyBullet 3B fizik simülatörü sürücüsü.

GUI modunda yerleşik KUKA LBR iiwa (kuka_iiwa/model.urdf) robotik kolunu
sahneye yükler, insan eklem açılarını (derece) kolayca ayarlanabilir eksen
yönü/ofset dönüşümüyle radyan cinsine çevirip eklemlere gerçek zamanlı uygular.

Ayrıca KUKA iiwa URDF'sinde yerleşik tutucu parmağı bulunmadığından, uç işlevci
(end-effector) ucunda tutucu açısını (0°..90°) gerçek zamanlı gösteren 3B
dinamik çene çizgileri oluşturur.
"""

from __future__ import annotations

import math
from typing import Any

import pybullet as p
import pybullet_data

import config
from drivers.base_driver import BaseRobotDriver
from kinematics_filter import clamp


class PyBulletDriver(BaseRobotDriver):
    """PyBullet 3B fizik simülatörü üzerinde çalışan robotik kol sürücüsü."""

    def __init__(
        self,
        sim_config: config.PyBulletConfig = config.PYBULLET_CONFIG,
        use_gui: bool = True,
    ) -> None:
        self._cfg = sim_config
        # Çalışma zamanında eksen yönü/ofset değiştirilebilmesi için kopya sözlük
        self._joint_mapping: dict[str, config.PyBulletJointMap] = dict(
            sim_config.joint_mapping
        )
        self._closed: bool = False

        # PyBullet bağlantısını başlat
        connection_mode = p.GUI if use_gui else p.DIRECT
        self._client_id: int = p.connect(connection_mode)
        if self._client_id < 0:
            raise RuntimeError("PyBullet fizik motoruna bağlanılamadı.")

        # PyBullet yerleşik URDF veritabanını ekle
        p.setAdditionalSearchPath(
            pybullet_data.getDataPath(), physicsClientId=self._client_id
        )
        p.setGravity(0.0, 0.0, self._cfg.gravity_z, physicsClientId=self._client_id)

        # Daha temiz bir simülasyon görünümü için gereksiz yan panelleri gizle
        if use_gui:
            p.configureDebugVisualizer(
                p.COV_ENABLE_GUI, 0, physicsClientId=self._client_id
            )
            p.configureDebugVisualizer(
                p.COV_ENABLE_SHADOWS, 1, physicsClientId=self._client_id
            )
            p.resetDebugVisualizerCamera(
                cameraDistance=self._cfg.camera_distance,
                cameraYaw=self._cfg.camera_yaw,
                cameraPitch=self._cfg.camera_pitch,
                cameraTargetPosition=list(self._cfg.camera_target),
                physicsClientId=self._client_id,
            )

        # Zemin ve robotik kol URDF modellerini yükle
        self._plane_id: int = p.loadURDF(
            "plane.urdf", physicsClientId=self._client_id
        )
        self._robot_id: int = p.loadURDF(
            self._cfg.urdf_path,
            basePosition=list(self._cfg.base_position),
            useFixedBase=self._cfg.use_fixed_base,
            physicsClientId=self._client_id,
        )

        # URDF eklem limitlerini (radyan) oku
        self._num_joints: int = p.getNumJoints(
            self._robot_id, physicsClientId=self._client_id
        )
        self._urdf_limits_rad: dict[int, tuple[float, float]] = {}
        self._inspect_robot_joints()

        # 3B görsel tutucu çene çizgi kimlikleri (her karede güncellenir)
        self._gripper_line_ids: list[int] = [-1, -1, -1]
        self._use_gui: bool = use_gui

        # Robotu güvenli başlangıç pozisyonuna yerleştir
        self._initialize_safe_pose()

    def _inspect_robot_joints(self) -> None:
        """URDF eklemlerinin mekanik alt/üst sınırlarını (radyan) önbelleğe alır."""
        for idx in range(self._num_joints):
            info = p.getJointInfo(
                self._robot_id, idx, physicsClientId=self._client_id
            )
            lower_limit = float(info[8])
            upper_limit = float(info[9])
            # Bazı URDF'lerde alt >= üst ise limitsiz kabul edilir; ±pi ile sınırla
            if lower_limit < upper_limit:
                self._urdf_limits_rad[idx] = (lower_limit, upper_limit)
            else:
                self._urdf_limits_rad[idx] = (-math.pi, math.pi)

    def _initialize_safe_pose(self) -> None:
        """Robotu başlangıçta zıplama olmadan güvenli başlangıç duruşuna getirir."""
        for joint_idx, target_deg in self._cfg.fixed_joint_targets_deg.items():
            if 0 <= joint_idx < self._num_joints:
                rad = self._clamp_to_urdf(joint_idx, math.radians(target_deg))
                p.resetJointState(
                    self._robot_id, joint_idx, rad, physicsClientId=self._client_id
                )

        for name, deg in config.DEFAULT_SAFE_ANGLES.items():
            mapping = self._joint_mapping.get(name)
            if mapping is None or mapping.joint_index is None:
                continue
            rad = self._map_human_deg_to_robot_rad(name, deg)
            if rad is not None:
                p.resetJointState(
                    self._robot_id,
                    mapping.joint_index,
                    rad,
                    physicsClientId=self._client_id,
                )

    def set_joint_axis_config(
        self,
        joint_name: str,
        direction: float | None = None,
        offset_deg: float | None = None,
        scale: float | None = None,
    ) -> None:
        """
        Çalışma zamanında bir eklemin yönünü (+1/-1), ofsetini veya ölçeğini
        hızlıca değiştirmek için yardımcı metot.
        """
        if joint_name not in self._joint_mapping:
            raise KeyError(f"Bilinmeyen eklem adı: {joint_name}")

        cur = self._joint_mapping[joint_name]
        self._joint_mapping[joint_name] = config.PyBulletJointMap(
            joint_index=cur.joint_index,
            direction=cur.direction if direction is None else direction,
            offset_deg=cur.offset_deg if offset_deg is None else offset_deg,
            scale=cur.scale if scale is None else scale,
            max_force=cur.max_force,
            position_gain=cur.position_gain,
            velocity_gain=cur.velocity_gain,
        )

    def _clamp_to_urdf(self, joint_index: int, target_rad: float) -> float:
        """Hedef radyan açıyı ilgili URDF ekleminin mekanik sınırlarına hapseder."""
        low, high = self._urdf_limits_rad.get(joint_index, (-math.pi, math.pi))
        return clamp(target_rad, low, high)

    def _map_human_deg_to_robot_rad(
        self, joint_name: str, human_deg: float
    ) -> float | None:
        """
        İnsan eklem açısını (derece) eksen yönü ve ofset ayarlarına göre
        PyBullet URDF eklem hedef açısına (radyan) çevirir.
        """
        mapping = self._joint_mapping.get(joint_name)
        if mapping is None or mapping.joint_index is None:
            return None
        if not (0 <= mapping.joint_index < self._num_joints):
            return None

        robot_deg = mapping.offset_deg + (mapping.direction * mapping.scale * human_deg)
        robot_rad = math.radians(robot_deg)
        return self._clamp_to_urdf(mapping.joint_index, robot_rad)

    def _update_visual_gripper(self, gripper_deg: float) -> None:
        """
        Uç işlevci (end-effector) konumunda tutucu açıklığını gerçek zamanlı
        gösteren 3B çene çizgilerini günceller.
        """
        if not self._use_gui:
            return

        ee_idx = self._cfg.end_effector_link_index
        if not (0 <= ee_idx < self._num_joints):
            return

        link_state: Any = p.getLinkState(
            self._robot_id,
            ee_idx,
            computeForwardKinematics=True,
            physicsClientId=self._client_id,
        )
        pos = link_state[4]   # Dünya koordinatında link konumu (x, y, z)
        orn = link_state[5]   # Dünya koordinatında link yönelimi (quaternion)
        rot_mat = p.getMatrixFromQuaternion(orn)

        # Linkin yerel X (sağ), Y (yan) ve Z (ileri/uç) birim vektörleri
        x_axis = (rot_mat[0], rot_mat[3], rot_mat[6])
        z_axis = (rot_mat[2], rot_mat[5], rot_mat[8])

        g_min, g_max = config.JOINT_LIMITS["gripper"]
        openness = clamp((gripper_deg - g_min) / max(1e-6, g_max - g_min), 0.0, 1.0)

        # Çene açıklığı: kapalı 1.5 cm -> tam açık 8.5 cm
        half_gap = 0.015 + openness * 0.070
        finger_len = 0.11

        def add_vec(
            base: tuple[float, float, float],
            axis: tuple[float, float, float],
            scale: float,
        ) -> list[float]:
            return [
                base[0] + axis[0] * scale,
                base[1] + axis[1] * scale,
                base[2] + axis[2] * scale,
            ]

        left_base = add_vec(pos, x_axis, -half_gap)
        right_base = add_vec(pos, x_axis, half_gap)
        left_tip = add_vec(tuple(left_base), z_axis, finger_len)
        right_tip = add_vec(tuple(right_base), z_axis, finger_len)

        # Kapalıyken kırmızıya, açıkken yeşile dönen görsel çene rengi
        jaw_color = [1.0 - openness, openness, 0.15]

        segments = [
            (left_base, right_base),  # Tutucu taban köprüsü
            (left_base, left_tip),    # Sol parmak
            (right_base, right_tip),  # Sağ parmak
        ]
        for i, (start_pt, end_pt) in enumerate(segments):
            kwargs: dict[str, Any] = {
                "lineColorRGB": jaw_color,
                "lineWidth": 5.0,
                "physicsClientId": self._client_id,
            }
            if self._gripper_line_ids[i] >= 0:
                kwargs["replaceItemUniqueId"] = self._gripper_line_ids[i]
            self._gripper_line_ids[i] = p.addUserDebugLine(start_pt, end_pt, **kwargs)

    def is_connected(self) -> bool:
        """PyBullet GUI penceresi ve fizik motoru bağlantısı açık mı?"""
        if self._closed:
            return False
        return bool(p.isConnected(self._client_id))

    def set_joint_angles(self, angles_dict: dict[str, float]) -> None:
        """
        Derece cinsinden gelen açıları radyan cinsine dönüştürüp PyBullet
        eklem motorlarına (POSITION_CONTROL) uygular ve simülasyonu ilerletir.
        """
        if not self.is_connected():
            return

        # 1. Kullanılmayan yardımcı eklemleri nötr açılarında kararlı tut
        for joint_idx, fixed_deg in self._cfg.fixed_joint_targets_deg.items():
            if 0 <= joint_idx < self._num_joints:
                target_rad = self._clamp_to_urdf(joint_idx, math.radians(fixed_deg))
                p.setJointMotorControl2(
                    bodyUniqueId=self._robot_id,
                    jointIndex=joint_idx,
                    controlMode=p.POSITION_CONTROL,
                    targetPosition=target_rad,
                    force=120.0,
                    positionGain=0.15,
                    velocityGain=1.0,
                    physicsClientId=self._client_id,
                )

        # 2. İnsan kol açılarını eşleştirilmiş robot eklemlerine gönder
        for joint_name, human_deg in angles_dict.items():
            mapping = self._joint_mapping.get(joint_name)
            if mapping is None or mapping.joint_index is None:
                continue

            target_rad = self._map_human_deg_to_robot_rad(joint_name, human_deg)
            if target_rad is None:
                continue

            p.setJointMotorControl2(
                bodyUniqueId=self._robot_id,
                jointIndex=mapping.joint_index,
                controlMode=p.POSITION_CONTROL,
                targetPosition=target_rad,
                force=mapping.max_force,
                positionGain=mapping.position_gain,
                velocityGain=mapping.velocity_gain,
                physicsClientId=self._client_id,
            )

        # 3. Fizik simülasyonunu birkaç alt adım ilerleterek akıcı hareket sağla
        for _ in range(self._cfg.simulation_steps_per_update):
            p.stepSimulation(physicsClientId=self._client_id)

        # 4. Tutucu için görsel 3B çeneleri güncelle
        if "gripper" in angles_dict:
            self._update_visual_gripper(angles_dict["gripper"])

    def close(self) -> None:
        """PyBullet bağlantısını güvenli biçimde sonlandırır."""
        if not self._closed and p.isConnected(self._client_id):
            p.disconnect(self._client_id)
        self._closed = True

"""
OpenCV ve MediaPipe (Pose + Hands) kullanarak bilgisayar kamerasından
gerçek zamanlı insan kol (omuz, dirsek, bilek) 3B koordinatlarını ve
tutucu (gripper) için başparmak-işaret parmağı açıklığını çıkaran modül.

Hem klasik MediaPipe Solutions API (mediapipe <= 0.10.30) hem de yeni
MediaPipe Tasks API (mediapipe >= 0.10.31) ile otomatik uyumludur.
"""

from __future__ import annotations

import math
import sys
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import cv2
import mediapipe as mp
import numpy as np

import config
from kinematics_filter import Vec3, clamp

# MediaPipe Pose eklem indeksleri
_POSE_INDEX_MAP: dict[str, tuple[int, int, int]] = {
    "RIGHT": (12, 14, 16),  # RIGHT_SHOULDER, RIGHT_ELBOW, RIGHT_WRIST
    "LEFT": (11, 13, 15),   # LEFT_SHOULDER,  LEFT_ELBOW,  LEFT_WRIST
}

# Üst vücut iskelet bağlantıları (görselleştirme için)
_UPPER_BODY_CONNECTIONS: tuple[tuple[int, int], ...] = (
    (11, 12),  # Sol omuz - Sağ omuz
    (11, 13),  # Sol üst kol
    (13, 15),  # Sol ön kol
    (12, 14),  # Sağ üst kol
    (14, 16),  # Sağ ön kol
    (11, 23),  # Sol gövde
    (12, 24),  # Sağ gövde
    (23, 24),  # Kalça hattı
)

# MediaPipe Hand iskelet bağlantıları (21 eklem)
_HAND_CONNECTIONS: tuple[tuple[int, int], ...] = (
    (0, 1), (1, 2), (2, 3), (3, 4),        # Başparmak
    (0, 5), (5, 6), (6, 7), (7, 8),        # İşaret parmağı
    (5, 9), (9, 10), (10, 11), (11, 12),   # Orta parmak
    (9, 13), (13, 14), (14, 15), (15, 16), # Yüzük parmağı
    (13, 17), (0, 17), (17, 18), (18, 19), (19, 20),  # Serçe parmak
)

# El eklem indeksleri
_HAND_WRIST = 0
_HAND_THUMB_TIP = 4
_HAND_INDEX_TIP = 8
_HAND_MIDDLE_MCP = 9


@dataclass
class TrackingData:
    """Tek bir kamera karesinden çıkarılan takip sonuçları."""

    frame: np.ndarray                 # İskelet çizilmiş BGR görüntü (HUD için hazır)
    shoulder: Vec3 | None             # 3B omuz koordinatı (yoksa None)
    elbow: Vec3 | None                # 3B dirsek koordinatı (yoksa None)
    wrist: Vec3 | None                # 3B bilek koordinatı (yoksa None)
    gripper_openness: float | None    # [0.0, 1.0] arası tutucu açıklığı (yoksa None)
    arm_visibility: float             # Kol eklemlerinin minimum görünürlük skoru [0, 1]


class ArmVisionTracker:
    """
    Bilgisayar kamerasından düşük gecikmeli kare okur, MediaPipe Pose ve Hands
    modellerini çalıştırır, takip edilen kolun 3B koordinatlarını ve başparmak-işaret
    parmağı açıklığını çıkarır.
    """

    def __init__(
        self,
        camera_index: int = config.CAMERA_INDEX,
        width: int = config.CAMERA_WIDTH,
        height: int = config.CAMERA_HEIGHT,
        fps: int = config.CAMERA_FPS,
        tracked_arm: Literal["RIGHT", "LEFT"] = config.TRACKED_ARM,
        mirror_display: bool = config.MIRROR_DISPLAY,
        min_visibility: float = config.MIN_LANDMARK_VISIBILITY,
    ) -> None:
        self.camera_index = camera_index
        self.width = width
        self.height = height
        self.fps = fps
        self.tracked_arm = tracked_arm
        self.mirror_display = mirror_display
        self.min_visibility = min_visibility

        self._shoulder_idx, self._elbow_idx, self._wrist_idx = _POSE_INDEX_MAP[tracked_arm]

        # Kamerayı aç
        self._cap = self._open_camera()

        # MediaPipe sürümüne göre uygun arka ucu (Solutions veya Tasks) başlat
        self._use_solutions: bool = hasattr(mp, "solutions")
        self._pose: Any = None
        self._hands: Any = None
        self._start_time_ms: int = int(time.monotonic() * 1000)
        self._last_timestamp_ms: int = -1

        if self._use_solutions:
            self._init_solutions_backend()
        else:
            self._init_tasks_backend()

    def _open_camera(self) -> cv2.VideoCapture:
        """Düşük gecikmeli kamera yakalama nesnesi oluşturur."""
        if sys.platform == "win32":
            cap = cv2.VideoCapture(self.camera_index, cv2.CAP_DSHOW)
            if not cap.isOpened():
                cap = cv2.VideoCapture(self.camera_index)
        else:
            cap = cv2.VideoCapture(self.camera_index)

        if not cap.isOpened():
            raise RuntimeError(
                f"Kamera (indeks={self.camera_index}) açılamadı. "
                "Kameranın bağlı olduğunu ve başka bir uygulama tarafından "
                "kullanılmadığını kontrol edin."
            )

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        cap.set(cv2.CAP_PROP_FPS, self.fps)
        # Tampon boyutunu 1'e düşürerek kamera gecikmesini (latency) en aza indir
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return cap

    def _init_solutions_backend(self) -> None:
        """Klasik MediaPipe Solutions (Pose + Hands) arka ucunu başlatır."""
        mp_pose = mp.solutions.pose
        mp_hands = mp.solutions.hands

        self._pose = mp_pose.Pose(
            static_image_mode=False,
            model_complexity=config.POSE_MODEL_COMPLEXITY,
            smooth_landmarks=True,
            enable_segmentation=False,
            min_detection_confidence=config.POSE_MIN_DETECTION_CONFIDENCE,
            min_tracking_confidence=config.POSE_MIN_TRACKING_CONFIDENCE,
        )
        self._hands = mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=2,
            model_complexity=0,  # Düşük gecikme için hafif el modeli
            min_detection_confidence=config.HANDS_MIN_DETECTION_CONFIDENCE,
            min_tracking_confidence=config.HANDS_MIN_TRACKING_CONFIDENCE,
        )

    def _ensure_task_model(self, filename: str, url: str) -> str:
        """MediaPipe Tasks API için gerekli .task model dosyasını indirir/doğrular."""
        model_dir = Path(__file__).resolve().parent / config.MODEL_CACHE_DIR
        model_dir.mkdir(parents=True, exist_ok=True)
        model_path = model_dir / filename
        if not model_path.exists():
            print(f"[VisionTracker] MediaPipe model dosyası indiriliyor: {filename} ...")
            urllib.request.urlretrieve(url, model_path)
            print(f"[VisionTracker] Model kaydedildi: {model_path}")
        return str(model_path)

    def _init_tasks_backend(self) -> None:
        """Yeni MediaPipe Tasks Vision (PoseLandmarker + HandLandmarker) arka ucunu başlatır."""
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision as mp_vision

        pose_model_path = self._ensure_task_model(
            "pose_landmarker_lite.task", config.POSE_TASK_MODEL_URL
        )
        hand_model_path = self._ensure_task_model(
            "hand_landmarker.task", config.HAND_TASK_MODEL_URL
        )

        pose_options = mp_vision.PoseLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=pose_model_path),
            running_mode=mp_vision.RunningMode.VIDEO,
            num_poses=1,
            min_pose_detection_confidence=config.POSE_MIN_DETECTION_CONFIDENCE,
            min_pose_presence_confidence=config.POSE_MIN_DETECTION_CONFIDENCE,
            min_tracking_confidence=config.POSE_MIN_TRACKING_CONFIDENCE,
        )
        hand_options = mp_vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=hand_model_path),
            running_mode=mp_vision.RunningMode.VIDEO,
            num_hands=2,
            min_hand_detection_confidence=config.HANDS_MIN_DETECTION_CONFIDENCE,
            min_hand_presence_confidence=config.HANDS_MIN_DETECTION_CONFIDENCE,
            min_tracking_confidence=config.HANDS_MIN_TRACKING_CONFIDENCE,
        )

        self._pose = mp_vision.PoseLandmarker.create_from_options(pose_options)
        self._hands = mp_vision.HandLandmarker.create_from_options(hand_options)

    def _next_timestamp_ms(self) -> int:
        """Tasks API VIDEO modu için kesin artan (monotonic) milisaniye zaman damgası."""
        ts = int(time.monotonic() * 1000) - self._start_time_ms
        if ts <= self._last_timestamp_ms:
            ts = self._last_timestamp_ms + 1
        self._last_timestamp_ms = ts
        return ts

    def _detect_raw_landmarks(
        self, rgb_frame: np.ndarray
    ) -> tuple[Any | None, Any | None, list[Any]]:
        """
        Aktif MediaPipe arka ucunu çalıştırarak standartlaştırılmış çıktıları döndürür.

        Returns:
            (pose_2d_landmarks, pose_world_landmarks, list_of_hand_landmarks)
        """
        if self._use_solutions:
            rgb_frame.flags.writeable = False
            pose_res = self._pose.process(rgb_frame)
            hand_res = self._hands.process(rgb_frame)
            rgb_frame.flags.writeable = True

            pose_2d = pose_res.pose_landmarks.landmark if pose_res.pose_landmarks else None
            pose_3d = (
                pose_res.pose_world_landmarks.landmark
                if pose_res.pose_world_landmarks
                else None
            )
            hands_list = (
                [h.landmark for h in hand_res.multi_hand_landmarks]
                if hand_res.multi_hand_landmarks
                else []
            )
            return pose_2d, pose_3d, hands_list

        # MediaPipe Tasks API (>= 0.10.31)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        ts_ms = self._next_timestamp_ms()
        pose_res = self._pose.detect_for_video(mp_image, ts_ms)
        hand_res = self._hands.detect_for_video(mp_image, ts_ms)

        pose_2d = pose_res.pose_landmarks[0] if pose_res.pose_landmarks else None
        pose_3d = (
            pose_res.pose_world_landmarks[0]
            if pose_res.pose_world_landmarks
            else None
        )
        hands_list = list(hand_res.hand_landmarks) if hand_res.hand_landmarks else []
        return pose_2d, pose_3d, hands_list

    @staticmethod
    def _landmark_visibility(lm: Any) -> float:
        """Eklem noktasının görünürlük skorunu güvenli biçimde döndürür."""
        vis = getattr(lm, "visibility", None)
        return float(vis) if vis is not None else 1.0

    @staticmethod
    def _lm_to_vec3(lm: Any) -> Vec3:
        """MediaPipe landmark nesnesini (x, y, z) demetine dönüştürür."""
        return (float(lm.x), float(lm.y), float(lm.z))

    def _select_tracked_hand(
        self,
        hands_list: list[Any],
        pose_wrist_2d: tuple[float, float] | None,
    ) -> Any | None:
        """
        Birden fazla el algılandığında takip edilen kola en yakın eli seçer.
        Böylece diğer el ekrana girse bile tutucu açısı bozulmaz.
        """
        if not hands_list:
            return None
        if len(hands_list) == 1 or pose_wrist_2d is None:
            return hands_list[0]

        wx, wy = pose_wrist_2d
        best_hand = min(
            hands_list,
            key=lambda h: math.hypot(
                float(h[_HAND_WRIST].x) - wx,
                float(h[_HAND_WRIST].y) - wy,
            ),
        )
        return best_hand

    @staticmethod
    def _compute_gripper_openness(hand_landmarks: Any) -> float | None:
        """
        Başparmak ucu (4) ile işaret parmağı ucu (8) arasındaki mesafeyi
        avuç içi referans uzunluğuna (0 -> 9) oranlayarak kamera mesafesinden
        bağımsız [0.0, 1.0] tutucu açıklığı hesaplar.
        """
        wrist = hand_landmarks[_HAND_WRIST]
        middle_mcp = hand_landmarks[_HAND_MIDDLE_MCP]
        thumb_tip = hand_landmarks[_HAND_THUMB_TIP]
        index_tip = hand_landmarks[_HAND_INDEX_TIP]

        palm_scale = math.sqrt(
            (wrist.x - middle_mcp.x) ** 2
            + (wrist.y - middle_mcp.y) ** 2
            + (wrist.z - middle_mcp.z) ** 2
        )
        if palm_scale < 1e-5:
            return None

        pinch_dist = math.sqrt(
            (thumb_tip.x - index_tip.x) ** 2
            + (thumb_tip.y - index_tip.y) ** 2
            + (thumb_tip.z - index_tip.z) ** 2
        )

        ratio = pinch_dist / palm_scale
        span = config.GRIPPER_MAX_RATIO - config.GRIPPER_MIN_RATIO
        if span <= 1e-6:
            return 0.0
        return clamp((ratio - config.GRIPPER_MIN_RATIO) / span, 0.0, 1.0)

    def _draw_skeleton(
        self,
        frame: np.ndarray,
        pose_2d: Any | None,
        selected_hand: Any | None,
        gripper_openness: float | None,
        arm_valid: bool,
    ) -> None:
        """Görüntü üzerine üst vücut iskeleti, takip edilen kol ve el çizimini yapar."""
        h, w = frame.shape[:2]

        def to_px(lm: Any) -> tuple[int, int]:
            return (int(clamp(lm.x, 0.0, 1.0) * w), int(clamp(lm.y, 0.0, 1.0) * h))

        # 1. Üst vücut iskeleti
        if pose_2d is not None:
            for start_i, end_i in _UPPER_BODY_CONNECTIONS:
                if start_i < len(pose_2d) and end_i < len(pose_2d):
                    lm_a, lm_b = pose_2d[start_i], pose_2d[end_i]
                    if (
                        self._landmark_visibility(lm_a) >= 0.35
                        and self._landmark_visibility(lm_b) >= 0.35
                    ):
                        cv2.line(frame, to_px(lm_a), to_px(lm_b), (140, 140, 140), 2, cv2.LINE_AA)

            # Takip edilen kolu kalın ve belirgin renkle vurgula
            arm_color = (0, 230, 120) if arm_valid else (0, 165, 255)
            p_sh = to_px(pose_2d[self._shoulder_idx])
            p_el = to_px(pose_2d[self._elbow_idx])
            p_wr = to_px(pose_2d[self._wrist_idx])

            cv2.line(frame, p_sh, p_el, arm_color, 4, cv2.LINE_AA)
            cv2.line(frame, p_el, p_wr, arm_color, 4, cv2.LINE_AA)
            for pt in (p_sh, p_el, p_wr):
                cv2.circle(frame, pt, 7, (255, 255, 255), -1, cv2.LINE_AA)
                cv2.circle(frame, pt, 5, arm_color, -1, cv2.LINE_AA)

        # 2. Seçili el ve tutucu (başparmak - işaret parmağı) göstergesi
        if selected_hand is not None:
            for a, b in _HAND_CONNECTIONS:
                cv2.line(
                    frame,
                    to_px(selected_hand[a]),
                    to_px(selected_hand[b]),
                    (200, 180, 60),
                    1,
                    cv2.LINE_AA,
                )

            p_thumb = to_px(selected_hand[_HAND_THUMB_TIP])
            p_index = to_px(selected_hand[_HAND_INDEX_TIP])
            openness = gripper_openness if gripper_openness is not None else 0.0
            # Kapalı -> Kırmızı, Açık -> Yeşil renk geçişi
            pinch_color = (0, int(255 * openness), int(255 * (1.0 - openness)))
            cv2.line(frame, p_thumb, p_index, pinch_color, 3, cv2.LINE_AA)
            cv2.circle(frame, p_thumb, 6, pinch_color, -1, cv2.LINE_AA)
            cv2.circle(frame, p_index, 6, pinch_color, -1, cv2.LINE_AA)

    def read_and_track(self) -> TrackingData | None:
        """
        Kameradan bir kare okur, kol/el takibini yapar ve çizilmiş kare ile
        eklem verilerini döndürür. Kamera okuma başarısızsa None döndürür.
        """
        ret, frame = self._cap.read()
        if not ret or frame is None:
            return None

        # MediaPipe her zaman ham (çevrilmemiş) RGB kare üzerinde çalıştırılır
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        pose_2d, pose_3d, hands_list = self._detect_raw_landmarks(rgb_frame)

        shoulder: Vec3 | None = None
        elbow: Vec3 | None = None
        wrist: Vec3 | None = None
        pose_wrist_2d: tuple[float, float] | None = None
        arm_visibility: float = 0.0

        # Kol eklemleri ve görünürlük (occlusion) kontrolü
        if pose_2d is not None:
            lm_sh_2d = pose_2d[self._shoulder_idx]
            lm_el_2d = pose_2d[self._elbow_idx]
            lm_wr_2d = pose_2d[self._wrist_idx]

            arm_visibility = min(
                self._landmark_visibility(lm_sh_2d),
                self._landmark_visibility(lm_el_2d),
                self._landmark_visibility(lm_wr_2d),
            )
            pose_wrist_2d = (float(lm_wr_2d.x), float(lm_wr_2d.y))

            if arm_visibility >= self.min_visibility:
                # 3B kinematik için öncelikle metrik pose_world_landmarks kullanılır
                src = pose_3d if pose_3d is not None else pose_2d
                shoulder = self._lm_to_vec3(src[self._shoulder_idx])
                elbow = self._lm_to_vec3(src[self._elbow_idx])
                wrist = self._lm_to_vec3(src[self._wrist_idx])

        # Tutucu (başparmak - işaret parmağı açıklığı)
        selected_hand = self._select_tracked_hand(hands_list, pose_wrist_2d)
        gripper_openness = (
            self._compute_gripper_openness(selected_hand)
            if selected_hand is not None
            else None
        )

        # İskeleti çiz, ardından ayna görünümü isteniyorsa yatay çevir
        self._draw_skeleton(
            frame=frame,
            pose_2d=pose_2d,
            selected_hand=selected_hand,
            gripper_openness=gripper_openness,
            arm_valid=(shoulder is not None),
        )
        if self.mirror_display:
            frame = cv2.flip(frame, 1)

        return TrackingData(
            frame=frame,
            shoulder=shoulder,
            elbow=elbow,
            wrist=wrist,
            gripper_openness=gripper_openness,
            arm_visibility=arm_visibility,
        )

    def close(self) -> None:
        """Kamera ve MediaPipe kaynaklarını temiz biçimde serbest bırakır."""
        if self._pose is not None:
            try:
                self._pose.close()
            except Exception:
                pass
            self._pose = None

        if self._hands is not None:
            try:
                self._hands.close()
            except Exception:
                pass
            self._hands = None

        if self._cap is not None and self._cap.isOpened():
            self._cap.release()

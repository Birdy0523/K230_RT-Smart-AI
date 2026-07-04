"""
K230人脸识别系统 - 活体检测模块（照片攻击检测）
在PC端运行，使用PC摄像头进行人脸活体检测。
"""
import cv2
import numpy as np
from collections import deque
from typing import Tuple, Optional


class LivenessDetector:
    """活体检测器：结合眨眼检测和纹理分析判断是否为真人"""

    def __init__(self):
        self.ear_history = deque(maxlen=100)
        self.blink_counter = 0
        self.blink_detected = False
        self.ear_threshold = 0.21
        self.consecutive_low_ear = 0
        self.consecutive_low_threshold = 3
        self.laplacian_threshold = 100
        self.landmark_stability = deque(maxlen=30)
        self.last_nose_pos = None

    def calculate_ear(self, eye_points: np.ndarray) -> float:
        """计算眼睛长宽比 (Eye Aspect Ratio)"""
        v1 = eye_points[1] - eye_points[5]
        v2 = eye_points[2] - eye_points[4]
        h = eye_points[0] - eye_points[3]
        ear = (np.linalg.norm(v1) + np.linalg.norm(v2)) / (2.0 * np.linalg.norm(h) + 1e-7)
        return float(ear)

    def check_blink(self, landmarks) -> bool:
        """检测是否眨眼"""
        left_eye = np.array([(landmarks[i].x, landmarks[i].y) for i in [33, 160, 158, 133, 153, 144]], dtype=np.float64)
        right_eye = np.array([(landmarks[i].x, landmarks[i].y) for i in [362, 385, 387, 263, 373, 380]], dtype=np.float64)

        left_ear = self.calculate_ear(left_eye)
        right_ear = self.calculate_ear(right_eye)
        avg_ear = (left_ear + right_ear) / 2.0
        self.ear_history.append(avg_ear)

        if avg_ear < self.ear_threshold:
            self.consecutive_low_ear += 1
        else:
            if self.consecutive_low_ear >= self.consecutive_low_threshold:
                self.blink_counter += 1
                self.blink_detected = True
            self.consecutive_low_ear = 0

        return self.blink_detected

    def check_texture(self, face_roi: np.ndarray) -> float:
        """检查面部纹理（拉普拉斯方差）：照片通常更模糊"""
        if face_roi.size == 0 or face_roi.shape[0] < 20 or face_roi.shape[1] < 20:
            return 0.0
        gray = cv2.cvtColor(face_roi, cv2.COLOR_BGR2GRAY) if len(face_roi.shape) == 3 else face_roi
        gray = cv2.resize(gray, (100, 100))
        laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
        return laplacian_var

    def check_motion(self, landmarks) -> float:
        """检查面部微动：真人会有自然微动，照片完全静止"""
        nose = (landmarks[1].x, landmarks[1].y)
        if self.last_nose_pos is None:
            self.last_nose_pos = nose
            return 1.0
        movement = np.sqrt((nose[0] - self.last_nose_pos[0]) ** 2 + (nose[1] - self.last_nose_pos[1]) ** 2)
        self.landmark_stability.append(movement)
        self.last_nose_pos = nose
        if len(self.landmark_stability) < 30:
            return 1.0
        avg_movement = np.mean(self.landmark_stability)
        return min(avg_movement / 2.0, 1.0)

    def is_liveness(self, face_roi: np.ndarray, landmarks) -> Tuple[bool, str, float]:
        """
        综合活体检测
        返回: (is_alive, reason, confidence)
        """
        has_blinked = self.check_blink(landmarks)
        texture_score = self.check_texture(face_roi)
        motion_score = self.check_motion(landmarks)

        texture_pass = texture_score > self.laplacian_threshold
        motion_pass = motion_score > 0.15

        detail_parts = []
        detail_parts.append(f"texture={texture_score:.1f}")
        detail_parts.append(f"motion={motion_score:.2f}")

        if has_blinked:
            return True, "blink_detected", 1.0

        if texture_pass and motion_pass:
            return True, "pass", 0.8
        elif not texture_pass and not motion_pass:
            return False, "photo_attack_suspected|" + "|".join(detail_parts), 0.2
        elif not texture_pass:
            return False, "low_texture|" + "|".join(detail_parts), 0.4
        else:
            return True, "motion_only|" + "|".join(detail_parts), 0.5

    def reset(self):
        self.ear_history.clear()
        self.blink_counter = 0
        self.blink_detected = False
        self.consecutive_low_ear = 0
        self.landmark_stability.clear()
        self.last_nose_pos = None

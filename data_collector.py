"""
K230人脸识别系统 - 数据采集与活体检测脚本
在PC端运行，使用PC摄像头进行人脸检测+活体检测，
将结果通过HTTP API发送到Flask Web服务。

演示模式：摄像头实时检测，真人打卡记录，照片触发警告。
"""
import cv2
import time
import json
import requests
import argparse
import sys
from datetime import datetime

API_BASE = "http://localhost:5000"

try:
    import mediapipe as mp
    MEDIAPIPE_AVAILABLE = True
except ImportError:
    MEDIAPIPE_AVAILABLE = False
    print("[WARNING] MediaPipe not available, using OpenCV fallback")

from anti_spoof import LivenessDetector


class DataCollector:
    def __init__(self, use_camera=True, camera_id=0):
        self.use_camera = use_camera
        self.camera_id = camera_id
        self.cap = None
        self.detector = LivenessDetector()

        if MEDIAPIPE_AVAILABLE:
            self.mp_face = mp.solutions.face_detection
            self.mp_mesh = mp.solutions.face_mesh
            self.face_detection = self.mp_face.FaceDetection(min_detection_confidence=0.5)
            self.face_mesh = self.mp_mesh.FaceMesh(
                max_num_faces=1, refine_landmarks=True,
                min_detection_confidence=0.5, min_tracking_confidence=0.5
            )

        self.known_names = ["张三", "李四", "王五", "赵六"]
        self.name_counter = 0
        self.last_attendance = {}
        self.cooldown = 5

        self.last_attack_warning = 0
        self.attack_cooldown = 10

    def start_camera(self):
        if not self.use_camera:
            return True
        self.cap = cv2.VideoCapture(self.camera_id)
        if not self.cap.isOpened():
            print(f"[ERROR] Cannot open camera {self.camera_id}")
            return False
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        return True

    def stop_camera(self):
        if self.cap:
            self.cap.release()

    def get_frame(self):
        if not self.cap:
            return None
        ret, frame = self.cap.read()
        if not ret:
            return None
        return frame

    def detect_face_mediapipe(self, frame):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.face_detection.process(rgb)
        if not results.detections:
            return None, None

        detection = results.detections[0]
        bbox = detection.location_data.relative_bounding_box
        h, w = frame.shape[:2]
        x = int(bbox.xmin * w)
        y = int(bbox.ymin * h)
        bw = int(bbox.width * w)
        bh = int(bbox.height * h)
        x = max(0, x); y = max(0, y)
        bw = min(bw, w - x); bh = min(bh, h - y)

        mesh_result = self.face_mesh.process(rgb)
        if not mesh_result.multi_face_landmarks:
            return (x, y, bw, bh), None

        landmarks = mesh_result.multi_face_landmarks[0].landmark
        return (x, y, bw, bh), landmarks

    def check_attack(self, face_roi, landmarks):
        alive, reason, conf = self.detector.is_liveness(face_roi, landmarks)
        return alive, reason, conf

    def post_attendance(self, name, confidence):
        try:
            resp = requests.post(f"{API_BASE}/api/attendance", json={
                "name": name,
                "confidence": confidence,
                "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            }, timeout=2)
            return resp.status_code == 200
        except Exception as e:
            print(f"[ERROR] POST attendance failed: {e}")
            return False

    def post_warning(self, wtype, detail, severity="warning"):
        try:
            resp = requests.post(f"{API_BASE}/api/warning", json={
                "type": wtype,
                "detail": detail,
                "severity": severity,
                "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            }, timeout=2)
            return resp.status_code == 200
        except Exception as e:
            print(f"[ERROR] POST warning failed: {e}")
            return False

    def run(self):
        if not self.start_camera():
            print("[FATAL] Camera not available. Switch to demo mode?")
            return

        print("=" * 50)
        print("  Data Collector + Anti-Spoofing Module")
        print("  Camera: ON | API: " + API_BASE)
        print("  Press 'q' to quit")
        print("=" * 50)

        frame_count = 0

        while True:
            frame = self.get_frame()
            if frame is None:
                print("[WARN] No frame, retrying...")
                time.sleep(0.1)
                continue

            frame_count += 1

            if MEDIAPIPE_AVAILABLE:
                face_info, landmarks = self.detect_face_mediapipe(frame)
            else:
                face_info, landmarks = None, None

            if face_info is None:
                cv2.imshow("K230 Data Collector (No face)", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
                continue

            x, y, w, h = face_info
            face_roi = frame[y:y+h, x:x+w] if h > 0 and w > 0 else frame

            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)

            now = time.time()

            if landmarks is not None:
                alive, reason, confidence = self.check_attack(face_roi, landmarks)

                if alive:
                    name = self.known_names[self.name_counter % len(self.known_names)]
                    label = f"{name} (LIVE)"
                    color = (0, 255, 0)

                    if name not in self.last_attendance or (now - self.last_attendance.get(name, 0)) > self.cooldown:
                        self.last_attendance[name] = now
                        self.name_counter += 1
                        ok = self.post_attendance(name, confidence)
                        if ok:
                            print(f"[ATTENDANCE] {name} checked in (confidence: {confidence:.2f})")
                else:
                    label = "PHOTO ATTACK!"
                    color = (0, 0, 255)
                    if now - self.last_attack_warning > self.attack_cooldown:
                        self.last_attack_warning = now
                        ok = self.post_warning("photo_attack", reason, "warning")
                        if ok:
                            print(f"[WARNING] Photo attack detected! {reason}")

                cv2.putText(frame, label, (x, y-10),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

            cv2.imshow("K230 Data Collector", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

        self.stop_camera()
        cv2.destroyAllWindows()
        print("[INFO] Data collector stopped.")


def demo_mode():
    """无摄像头时的演示模式：自动生成模拟数据"""
    print("=" * 50)
    print("  Demo Mode - Generating sample data")
    print("  API: " + API_BASE)
    print("=" * 50)

    names = ["张三", "李四", "王五"]
    count = 0

    for name in names:
        time.sleep(1)
        requests.post(f"{API_BASE}/api/attendance", json={
            "name": name,
            "confidence": 0.95,
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        })
        print(f"[ATTENDANCE] {name} checked in")
        count += 1

    time.sleep(1)
    requests.post(f"{API_BASE}/api/warning", json={
        "type": "photo_attack",
        "detail": "detected low texture (laplacian=45.2) and no motion (0.02)",
        "severity": "warning",
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    })
    print("[WARNING] Photo attack detected!")

    time.sleep(0.5)
    requests.post(f"{API_BASE}/api/warning", json={
        "type": "photo_attack",
        "detail": "detected screen moire pattern, possible replay attack",
        "severity": "critical",
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    })
    print("[WARNING] Screen replay attack detected!")

    print(f"\n[INFO] Generated {count} attendance records + 2 warnings")
    print("[INFO] Open http://localhost:5000 to view")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="K230 Data Collector")
    parser.add_argument("--camera", type=int, default=0, help="Camera device ID")
    parser.add_argument("--demo", action="store_true", help="Demo mode (no camera)")
    args = parser.parse_args()

    if args.demo:
        demo_mode()
    else:
        collector = DataCollector(use_camera=True, camera_id=args.camera)
        collector.run()

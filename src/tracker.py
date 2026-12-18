from collections import defaultdict, deque
import math
import numpy as np
from ultralytics import YOLO

from src.homography import FieldHomography


class RobotTracker:
    def __init__(self, model_path: str, homography: FieldHomography, fps: float):
        self.model = YOLO(model_path)
        self.homography = homography
        self.fps = fps
        # Păstrăm ultimele N poziții în metri pentru calculul vitezei
        self.history: dict[int, deque[tuple[float, float, int]]] = defaultdict(
            lambda: deque(maxlen=10)
        )
        self.speeds: dict[int, float] = {}

    def process_frame(self, frame: np.ndarray, frame_idx: int) -> list[dict]:
        """Rulează tracking-ul și întoarce lista de roboți cu coordonate și viteză."""
        results = self.model.track(
            frame,
            persist=True,
            tracker="bytetrack.yaml",
            verbose=False,
        )

        detections = []
        if not results or results[0].boxes.id is None:
            return detections

        boxes = results[0].boxes.xyxy.cpu().numpy()
        track_ids = results[0].boxes.id.int().cpu().numpy()

        for box, track_id in zip(boxes, track_ids):
            x1, y1, x2, y2 = box
            # Folosim centrul de jos al box-ului (contactul cu podeaua)
            foot_x = float((x1 + x2) / 2.0)
            foot_y = float(y2)

            xm, ym = self.homography.pixel_to_meters(foot_x, foot_y)
            self.history[int(track_id)].append((xm, ym, frame_idx))

            speed_mps = self._estimate_speed(int(track_id))
            self.speeds[int(track_id)] = speed_mps

            detections.append(
                {
                    "id": int(track_id),
                    "bbox": (int(x1), int(y1), int(x2), int(y2)),
                    "pos_m": (xm, ym),
                    "speed_mps": speed_mps,
                }
            )

        return detections

    def _estimate_speed(self, track_id: int) -> float:
        """Calculează viteza și aplică smoothing EMA pentru a reduce jitter-ul."""
        pts = self.history[track_id]
        if len(pts) < 5:
            return 0.0

        x0, y0, f0 = pts[0]
        x1, y1, f1 = pts[-1]
        dt = (f1 - f0) / self.fps
        if dt <= 0:
            return 0.0

        dist = math.hypot(x1 - x0, y1 - y0)
        raw_speed = dist / dt

        # Exponential Moving Average pentru a elimina salturile bruște
        prev_speed = self.speeds.get(track_id, raw_speed)
        alpha = 0.25
        return alpha * raw_speed + (1.0 - alpha) * prev_speed

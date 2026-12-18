import cv2
import numpy as np

from src.analytics import MatchAnalytics, Zone
from src.homography import FIELD_SIZE_METERS, FieldHomography
from src.tracker import RobotTracker


def draw_minimap(detections: list[dict], size: int = 400) -> np.ndarray:
    """Generează harta 2D de sus a terenului FTC."""
    canvas = np.full((size, size, 3), 30, dtype=np.uint8)

    # Grilă simplă (6x6 tile-uri FTC)
    step = size // 6
    for i in range(1, 6):
        cv2.line(canvas, (i * step, 0), (i * step, size), (60, 60, 60), 1)
        cv2.line(canvas, (0, i * step), (size, i * step), (60, 60, 60), 1)

    for det in detections:
        xm, ym = det["pos_m"]
        px = int((xm / FIELD_SIZE_METERS) * size)
        py = int((ym / FIELD_SIZE_METERS) * size)
        if 0 <= px < size and 0 <= py < size:
            cv2.circle(canvas, (px, py), 10, (0, 200, 255), -1)
            cv2.putText(
                canvas,
                f"#{det['id']} {det['speed_mps']:.1f}m/s",
                (px + 12, py + 4),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (255, 255, 255),
                1,
            )
    return canvas


def main(video_path: str, model_path: str = "yolo11n.pt"):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Nu pot deschide video-ul: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    ret, first_frame = cap.read()
    if not ret:
        raise RuntimeError("Nu pot citi primul frame.")

    homography = FieldHomography()
    if not homography.calibrate_from_frame(first_frame):
        print("Calibrare anulată.")
        return

    tracker = RobotTracker(model_path=model_path, homography=homography, fps=fps)

    # Definire zone pentru cycle time (în metri pe terenul de 3.66m x 3.66m)
    loading_zone = Zone("Loading", x_min=0.0, y_min=0.0, x_max=1.2, y_max=1.2)
    scoring_zone = Zone("Scoring", x_min=2.4, y_min=2.4, x_max=3.66, y_max=3.66)
    analytics = MatchAnalytics(
        fps=fps,
        loading_zone=loading_zone,
        scoring_zone=scoring_zone,
    )

    # Revenim la frame-ul 0
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    frame_idx = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        detections = tracker.process_frame(frame, frame_idx)
        analytics.update(frame_idx, detections)

        for det in detections:
            x1, y1, x2, y2 = det["bbox"]
            label = f"ID {det['id']} | {det['speed_mps']:.2f} m/s"
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(
                frame,
                label,
                (x1, max(y1 - 8, 15)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 255, 0),
                2,
            )

        minimap = draw_minimap(detections, size=400)
        cv2.imshow("FTC Match Analysis", frame)
        cv2.imshow("Bird's-Eye View (2D)", minimap)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
        frame_idx += 1

    cap.release()
    cv2.destroyAllWindows()

    # Exportă datele și afișează rezumatul la final
    analytics.export_csv("data/match_analytics.csv")
    print("Rezumat cicluri:", analytics.summary())


if __name__ == "__main__":
    main("data/match.mp4")

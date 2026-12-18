import cv2
import numpy as np

# Dimensiunea reală a unui teren FTC (12 ft x 12 ft = 3.6576 m)
FIELD_SIZE_METERS = 3.66


class FieldHomography:
    def __init__(self, field_size_m: float = FIELD_SIZE_METERS):
        self.field_size_m = field_size_m
        self.matrix: np.ndarray | None = None
        self.src_points: list[tuple[int, int]] = []

    def calibrate_from_frame(self, frame: np.ndarray) -> bool:
        """Deschide o fereastră și cere utilizatorului să selecteze 4 colțuri."""
        self.src_points = []
        display = frame.copy()
        window_name = "Selecteaza 4 colturi (TL, TR, BR, BL) - 'r' reset, 'q' anulare"

        def on_mouse(event, x, y, flags, param):
            if event == cv2.EVENT_LBUTTONDOWN and len(self.src_points) < 4:
                self.src_points.append((x, y))
                cv2.circle(display, (x, y), 6, (0, 255, 0), -1)
                cv2.putText(
                    display,
                    str(len(self.src_points)),
                    (x + 8, y - 8),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0),
                    2,
                )
                if len(self.src_points) > 1:
                    cv2.line(display, self.src_points[-2], self.src_points[-1], (0, 255, 0), 2)
                if len(self.src_points) == 4:
                    cv2.line(display, self.src_points[3], self.src_points[0], (0, 255, 0), 2)
                cv2.imshow(window_name, display)

        cv2.imshow(window_name, display)
        cv2.setMouseCallback(window_name, on_mouse)

        while True:
            key = cv2.waitKey(20) & 0xFF
            if key == ord("r"):
                self.src_points = []
                display = frame.copy()
                cv2.imshow(window_name, display)
            elif key == ord("q"):
                cv2.destroyWindow(window_name)
                return False
            elif len(self.src_points) == 4:
                cv2.waitKey(300)
                break

        cv2.destroyWindow(window_name)
        self._compute_matrix()
        return True

    def _compute_matrix(self):
        src = np.array(self.src_points, dtype=np.float32)
        dst = np.array(
            [
                [0.0, 0.0],
                [self.field_size_m, 0.0],
                [self.field_size_m, self.field_size_m],
                [0.0, self.field_size_m],
            ],
            dtype=np.float32,
        )
        self.matrix = cv2.getPerspectiveTransform(src, dst)

    def pixel_to_meters(self, x: float, y: float) -> tuple[float, float]:
        """Transformă un punct (x, y) din pixeli în coordonate reale (metri)."""
        if self.matrix is None:
            raise ValueError("Homografia nu este calibrată!")
        pt = np.array([[[x, y]]], dtype=np.float32)
        transformed = cv2.perspectiveTransform(pt, self.matrix)
        return float(transformed[0][0][0]), float(transformed[0][0][1])

from collections import defaultdict
import csv
from pathlib import Path


class Zone:
    """Zonă dreptunghiulară în metri pe terenul FTC (3.66m x 3.66m)."""

    def __init__(self, name: str, x_min: float, y_min: float, x_max: float, y_max: float):
        self.name = name
        self.x_min = x_min
        self.y_min = y_min
        self.x_max = x_max
        self.y_max = y_max

    def contains(self, x: float, y: float) -> bool:
        return self.x_min <= x <= self.x_max and self.y_min <= y <= self.y_max


class MatchAnalytics:
    def __init__(self, fps: float, loading_zone: Zone, scoring_zone: Zone):
        self.fps = fps
        self.loading_zone = loading_zone
        self.scoring_zone = scoring_zone

        # Starea curentă pentru cycle time: "idle" -> "loaded" -> "scoring"
        self.robot_state: dict[int, str] = defaultdict(lambda: "idle")
        self.cycle_start_frame: dict[int, int] = {}
        self.cycles_sec: dict[int, list[float]] = defaultdict(list)

        # Log pentru export CSV
        self.records: list[dict] = []

    def update(self, frame_idx: int, detections: list[dict]):
        timestamp = frame_idx / self.fps

        for det in detections:
            rid = det["id"]
            xm, ym = det["pos_m"]
            speed = det["speed_mps"]

            # 1. Salvăm înregistrarea pentru CSV / heatmap
            self.records.append(
                {
                    "frame": frame_idx,
                    "time_s": round(timestamp, 3),
                    "robot_id": rid,
                    "x_m": round(xm, 3),
                    "y_m": round(ym, 3),
                    "speed_mps": round(speed, 3),
                }
            )

            # 2. State machine simplu pentru detecția ciclurilor
            in_load = self.loading_zone.contains(xm, ym)
            in_score = self.scoring_zone.contains(xm, ym)
            state = self.robot_state[rid]

            if in_load and state == "idle":
                self.robot_state[rid] = "loaded"
                self.cycle_start_frame[rid] = frame_idx
            elif in_score and state == "loaded":
                start_f = self.cycle_start_frame.get(rid, frame_idx)
                duration = (frame_idx - start_f) / self.fps
                if duration > 1.0:  # ignorăm zgomotul / trecerile instantanee
                    self.cycles_sec[rid].append(round(duration, 2))
                self.robot_state[rid] = "idle"

    def summary(self) -> dict[int, dict]:
        """Returnează statistici per robot (număr cicluri, medie cycle time)."""
        out = {}
        for rid, times in self.cycles_sec.items():
            out[rid] = {
                "cycles": len(times),
                "avg_cycle_s": round(sum(times) / len(times), 2) if times else 0.0,
                "best_cycle_s": min(times) if times else 0.0,
            }
        return out

    def export_csv(self, output_path: str = "data/match_analytics.csv"):
        if not self.records:
            return
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=self.records[0].keys())
            writer.writeheader()
            writer.writerows(self.records)
        print(f"Date exportate în: {output_path}")

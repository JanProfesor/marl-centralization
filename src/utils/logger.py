from __future__ import annotations

import csv
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List

from tqdm import tqdm


class MetricsLogger:
    def __init__(
        self, save_dir: str, run_name: str, paradigm: str, resume: bool = False
    ) -> None:
        self.run_dir = Path(save_dir) / run_name
        self.run_dir.mkdir(parents=True, exist_ok=True)

        self._csv_path = self.run_dir / "metrics.csv"
        self._fieldnames: List[str] = []
        self._fieldnames_set: set = set()
        self._rows: List[dict] = []

        if resume and self._csv_path.exists():
            with open(self._csv_path, newline="") as f:
                reader = csv.DictReader(f)
                self._fieldnames = list(reader.fieldnames or [])
                self._fieldnames_set = set(self._fieldnames)
                self._rows = list(reader)

        self._start = time.time()
        self._prefix = f"[{paradigm.upper()}]"

    def log(self, step: int, metrics: Dict[str, float]) -> None:
        row = {"step": step, **metrics}
        new_fields = [k for k in row if k not in self._fieldnames_set]

        if new_fields:
            self._fieldnames.extend(new_fields)
            self._fieldnames_set.update(new_fields)
            self._rows.append(row)
            self._rewrite_csv()
        else:
            self._rows.append(row)
            self._append_csv(row)

        elapsed = time.time() - self._start
        ts = datetime.now().strftime("%H:%M:%S")
        parts = [f"{ts} {self._prefix}", f"step={step}", f"t={elapsed:.0f}s"]
        parts += [
            f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}"
            for k, v in metrics.items()
        ]
        tqdm.write("  ".join(parts))

    def close(self) -> None:
        pass

    @property
    def run_dir_path(self) -> Path:
        return self.run_dir

    def _rewrite_csv(self) -> None:
        with open(self._csv_path, "w", newline="") as f:
            writer = csv.DictWriter(
                f, fieldnames=self._fieldnames, extrasaction="ignore"
            )
            writer.writeheader()
            for r in self._rows:
                writer.writerow({k: r.get(k, "") for k in self._fieldnames})

    def _append_csv(self, row: dict) -> None:
        with open(self._csv_path, "a", newline="") as f:
            writer = csv.DictWriter(
                f, fieldnames=self._fieldnames, extrasaction="ignore"
            )
            writer.writerow({k: row.get(k, "") for k in self._fieldnames})

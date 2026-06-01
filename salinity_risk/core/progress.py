from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field


@dataclass(slots=True)
class ProgressTracker:
    logger: logging.Logger
    label: str
    total: int
    log_interval: int
    start_time: float = field(default_factory=time.perf_counter)

    def update(self, current: int) -> None:
        if current % self.log_interval != 0 and current != self.total:
            return
        elapsed = max(time.perf_counter() - self.start_time, 1e-6)
        rate = current / elapsed
        percent = (current / self.total) * 100 if self.total else 0.0
        eta_seconds = ((self.total - current) / rate) if rate > 0 and self.total else 0.0
        self.logger.info(
            "%s progress: %s/%s (%.2f%%), %.2f windows/s, ETA %.1fs",
            self.label,
            current,
            self.total,
            percent,
            rate,
            eta_seconds,
        )

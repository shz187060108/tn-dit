from __future__ import annotations

from collections import defaultdict


class AverageMeter:
    def __init__(self):
        self.sum = 0.0
        self.count = 0

    def update(self, value: float, n: int = 1) -> None:
        self.sum += float(value) * n
        self.count += n

    @property
    def avg(self) -> float:
        if self.count == 0:
            return 0.0
        return self.sum / self.count


class MeterDict:
    def __init__(self):
        self.meters = defaultdict(AverageMeter)

    def update(self, metrics: dict, n: int = 1) -> None:
        for k, v in metrics.items():
            self.meters[k].update(float(v), n)

    def averages(self) -> dict:
        return {k: m.avg for k, m in self.meters.items()}

    def reset(self) -> None:
        self.meters.clear()

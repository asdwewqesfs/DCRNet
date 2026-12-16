"""Lightweight running meter utility."""

import torch


class AvgMeter:
    """Sliding-window average meter for training logs."""

    def __init__(self, window=40):
        self.window = window
        self.reset()

    def reset(self):
        self.val = 0.0
        self.avg = 0.0
        self.sum = 0.0
        self.count = 0
        self.history = []

    def update(self, val, n=1):
        val_f = float(val.item() if isinstance(val, torch.Tensor) else val)
        self.val = val_f
        self.sum += val_f * n
        self.count += n
        self.avg = self.sum / max(1, self.count)
        self.history.append(val_f)
        if len(self.history) > self.window:
            self.history.pop(0)

    def show(self):
        if not self.history:
            return 0.0
        return sum(self.history) / len(self.history)

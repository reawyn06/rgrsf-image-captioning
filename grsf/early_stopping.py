"""Serializable early stopping for a metric that must increase."""
import math
from dataclasses import dataclass, asdict

@dataclass
class EarlyStopping:
    patience: int = 5
    min_delta: float = 0.0
    best: float = float('-inf')
    bad_epochs: int = 0

    def __post_init__(self):
        if self.patience < 0 or not math.isfinite(self.min_delta) or self.min_delta < 0:
            raise ValueError('patience and finite min_delta must be nonnegative')

    @property
    def stopped(self):
        return self.patience > 0 and self.bad_epochs >= self.patience

    def update(self, value):
        if not math.isfinite(value):
            raise FloatingPointError('Nonfinite validation CIDEr')
        if value > self.best + self.min_delta:
            self.best = value
            self.bad_epochs = 0
        else:
            self.bad_epochs += 1
        return self.stopped

    def state_dict(self):
        return asdict(self)

    def load_state_dict(self, state):
        if (state['patience'], state['min_delta']) != (self.patience, self.min_delta):
            raise ValueError('Early stopping configuration differs')
        best = float(state['best'])
        bad = state['bad_epochs']
        if not math.isfinite(best) or not isinstance(bad, int) or bad < 0:
            raise ValueError('Invalid saved early stopping state')
        self.best, self.bad_epochs = best, bad

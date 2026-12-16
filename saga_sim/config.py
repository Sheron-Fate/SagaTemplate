from dataclasses import asdict, dataclass, replace
import math

NAMES = ("Order", "Inventory", "Payment", "Delivery")


@dataclass(frozen=True)
class Config:
    arrival_rate: float = 20.0
    channels: tuple[int, ...] = (4, 4, 8, 4)
    service_means: tuple[float, ...] = (0.020, 0.030, 0.120, 0.040)
    compensation_means: tuple[float, ...] = (0.015, 0.020)
    cv: float = 0.5
    failure_probs: tuple[float, ...] = (0.01, 0.03, 0.05, 0.02)
    compensation_failure: float = 0.05
    retries: int = 2
    retry_delay: float = 0.2
    timeout: float | None = 1.0
    broker_mean: float = 0.005
    horizon: float = 3600.0
    warmup: float = 300.0
    isolation: str = "isolated"
    inventory_keys: int = 20

    def __post_init__(self):
        if self.isolation not in ("isolated", "none", "semantic"):
            raise ValueError("isolation must be isolated, none or semantic")
        if isinstance(self.inventory_keys, bool) or not isinstance(self.inventory_keys, int) or self.inventory_keys < 1:
            raise ValueError("inventory_keys must be a positive integer")
        for name, size in (("channels", 4), ("service_means", 4),
                           ("compensation_means", 2), ("failure_probs", 4)):
            value = tuple(getattr(self, name))
            object.__setattr__(self, name, value)
            if len(value) != size:
                raise ValueError(f"{name} must contain {size} values")
        for name in ("arrival_rate", "horizon"):
            self._positive(name, getattr(self, name))
        if not math.isfinite(self.warmup) or not 0 <= self.warmup < self.horizon:
            raise ValueError("Require 0 <= warmup < horizon")
        if any(isinstance(c, bool) or not isinstance(c, int) or c <= 0 for c in self.channels):
            raise ValueError("Channels must be positive integers")
        for value in (*self.service_means, *self.compensation_means):
            self._positive("service mean", value)
        for value in (*self.failure_probs, self.compensation_failure):
            if not math.isfinite(value) or not 0 <= value <= 1:
                raise ValueError("Probabilities must be in [0, 1]")
        if isinstance(self.retries, bool) or not isinstance(self.retries, int) or self.retries < 0:
            raise ValueError("retries must be a nonnegative integer")
        for name in ("cv", "retry_delay", "broker_mean"):
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
        if self.timeout is not None:
            self._positive("timeout", self.timeout)
        # Numerically equivalent configs (20 and 20.0) must have one scenario ID.
        for name in ("arrival_rate", "cv", "compensation_failure", "retry_delay",
                     "broker_mean", "horizon", "warmup"):
            object.__setattr__(self, name, float(getattr(self, name)))
        for name in ("service_means", "compensation_means", "failure_probs"):
            object.__setattr__(self, name, tuple(float(v) for v in getattr(self, name)))
        if self.timeout is not None:
            object.__setattr__(self, "timeout", float(self.timeout))

    @staticmethod
    def _positive(name, value):
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be finite and positive")

    def to_dict(self):
        # Canonical JSON-compatible representation also makes resume comparisons exact.
        return {key: list(value) if isinstance(value, tuple) else value
                for key, value in asdict(self).items()}

    def with_payment_failure(self, value):
        return replace(self, failure_probs=(*self.failure_probs[:2], value, self.failure_probs[3]))

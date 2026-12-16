import math
from collections import Counter

import numpy as np

from .config import NAMES
from .domain import Status, TERMINAL


class ResourceMetrics:
    """Piecewise-constant integrals clipped to the measurement window."""

    def __init__(self, warmup, horizon, capacity):
        self.warmup, self.horizon, self.capacity = warmup, horizon, capacity
        self.last = 0.0
        self.busy = self.queued = 0
        self.busy_area = self.queue_area = 0.0
        self.wait_sum = 0.0
        self.wait_count = 0
        self.max_busy = self.max_queue = 0
        self.attempts = self.timeouts = 0

    def touch(self, now):
        dt = max(0.0, min(now, self.horizon) - max(self.last, self.warmup))
        if dt:
            self.max_busy = max(self.max_busy, self.busy)
            self.max_queue = max(self.max_queue, self.queued)
        self.busy_area += self.busy * dt
        self.queue_area += self.queued * dt
        self.last = now

    def change(self, now, busy=0, queued=0):
        self.touch(now)
        self.busy += busy
        self.queued += queued
        assert 0 <= self.busy <= self.capacity and self.queued >= 0
        if self.warmup <= now < self.horizon:
            self.max_busy = max(self.max_busy, self.busy)
            self.max_queue = max(self.max_queue, self.queued)

    def acquired(self, now, wait, was_queued=True):
        self.change(now, busy=1, queued=-int(was_queued))
        if self.warmup <= now < self.horizon:
            self.wait_sum += wait
            self.wait_count += 1
            self.attempts += 1

    def result(self, now):
        self.touch(now)
        window = self.horizon - self.warmup
        return {
            "utilization": self.busy_area / (self.capacity * window),
            "mean_queue": self.queue_area / window,
            "mean_wait_s": self.wait_sum / self.wait_count if self.wait_count else None,
            "wait_sample_count": self.wait_count,
            "queue_at_horizon": self.queued, "busy_at_horizon": self.busy,
            "max_busy": self.max_busy, "max_queue": self.max_queue,
            "attempts_started": self.attempts, "timeouts_finished": self.timeouts,
        }


def distribution(values):
    if not values:
        return {"n": 0, "mean_s": None, "p95_s": None}
    return {"n": len(values), "mean_s": float(np.mean(values)),
            "p95_s": float(np.quantile(values, 0.95, method="linear"))}


def summarize(model):
    cfg = model.config
    cohort = [s for s in model.sagas if cfg.warmup <= s.arrival < cfg.horizon]
    counts = Counter(s.status.value if s.status in TERMINAL else "ACTIVE" for s in cohort)
    n = len(cohort)
    terminal = [s for s in cohort if s.status in TERMINAL]
    compensated = [s for s in cohort if s.status == Status.COMPENSATED]
    result = {
        "n": n, "arrivals_total": len(model.sagas),
        "counts": {key: counts[key] for key in ("COMPLETED", "COMPENSATED", "FAILED", "ACTIVE")},
        "proportions": {key: counts[key] / n if n else None
                        for key in ("COMPLETED", "COMPENSATED", "FAILED", "ACTIVE")},
        "lifetime": distribution([s.end - s.arrival for s in terminal]),
        "lifetime_by_status": {status.value: distribution([s.end - s.arrival for s in terminal
                                                            if s.status == status])
                               for status in (Status.COMPLETED, Status.COMPENSATED, Status.FAILED)},
        "recovery": distribution([s.end - s.failure_detected for s in compensated]),
        "inconsistency": distribution([s.end - s.first_effect if s.first_effect is not None else 0.0
                                        for s in compensated]),
        "mean_delivery_retries": sum(s.delivery_retries for s in cohort) / n if n else None,
        "mean_compensation_retries": sum(s.compensation_retries for s in cohort) / n if n else None,
        "residuals": {},
        "inventory": model.inventory.result(cohort),
        "services": {name: service.metrics.result(model.env.now)
                     for name, service in zip(NAMES, model.services)},
    }
    for group in ("FAILED", "ACTIVE"):
        items = [s for s in cohort if (s.status.value if s.status in TERMINAL else "ACTIVE") == group]
        result["residuals"][group] = {
            "n": len(items), "uncancelled_orders": sum(s.created and not s.cancelled for s in items),
            "reservations": sum(s.reserved for s in items), "payments": sum(s.paid for s in items),
            "deliveries": sum(s.delivery for s in items),
        }
    assert sum(result["counts"].values()) == n
    return result


def analytic_probabilities(config):
    """Independent attempts, completed cohort; includes timeout probabilities."""
    def fail(probability, mean):
        if config.timeout is None:
            tail = 0.0
        elif config.cv == 0:
            tail = float(mean > config.timeout)
        else:
            sigma = math.sqrt(math.log1p(config.cv ** 2))
            mu = math.log(mean) - sigma ** 2 / 2
            tail = 0.5 * math.erfc((math.log(config.timeout) - mu) / (sigma * math.sqrt(2)))
        return tail + (1 - tail) * probability

    p1, p2, p3, p4 = [fail(p, m) for p, m in zip(config.failure_probs, config.service_means)]
    if p4 >= 1:
        raise ValueError("Delivery cannot complete with effective failure probability 1")
    q1, q2 = [fail(config.compensation_failure, m) ** (config.retries + 1)
              for m in config.compensation_means]
    ok = (1 - p1) * (1 - p2) * (1 - p3)
    failed = (1 - p1) * p2 * q1 + (1 - p1) * (1 - p2) * p3 * (1 - (1 - q2) * (1 - q1))
    return {"COMPLETED": ok, "FAILED": failed, "COMPENSATED": 1 - ok - failed}

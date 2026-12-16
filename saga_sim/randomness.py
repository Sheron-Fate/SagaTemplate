"""Stable, separate streams; no reliance on Python's randomized hash()."""
import hashlib
import math
import random

from .domain import Attempt


def derived_seed(seed: int, label: str) -> int:
    return int.from_bytes(hashlib.sha256(f"{seed}:{label}".encode()).digest()[:8], "big")


class Randomness:
    def __init__(self, config, seed):
        self.config = config
        self.arrivals = random.Random(derived_seed(seed, "arrivals"))
        self.broker = random.Random(derived_seed(seed, "broker"))
        self.times = {op: random.Random(derived_seed(seed, f"duration:{op}"))
                      for op in ("T1", "T2", "T3", "T4", "C1", "C2")}
        self.failures = {op: random.Random(derived_seed(seed, f"failure:{op}"))
                         for op in self.times}
        self.sigma = math.sqrt(math.log1p(config.cv ** 2))

    def interarrival(self):
        return self.arrivals.expovariate(self.config.arrival_rate)

    def message_delay(self):
        return self.broker.expovariate(1 / self.config.broker_mean) if self.config.broker_mean else 0.0

    def attempt(self, saga_id, operation, number):
        index = int(operation[1]) - 1
        compensation = operation.startswith("C")
        means = self.config.compensation_means if compensation else self.config.service_means
        mean = means[index]
        duration = (self.times[operation].lognormvariate(math.log(mean) - self.sigma ** 2 / 2,
                                                       self.sigma)
                    if self.sigma else mean)
        probability = (self.config.compensation_failure if compensation
                       else self.config.failure_probs[index])
        failed = self.failures[operation].random() < probability
        # The Bernoulli draw is consumed for each attempt, including a timeout.
        if self.config.timeout is not None and duration > self.config.timeout:
            return Attempt(False, "timeout", self.config.timeout)
        return Attempt(not failed, "failure" if failed else "success", duration)


class ScriptedRandomness(Randomness):
    """Deterministic injection for meaningful transition/queue tests and trace demos.

    Keys are (saga_id, operation, attempt_number), values (duration, success).
    Unspecified operations use duration=default_duration and succeed.
    """

    def __init__(self, config, script=None, default_duration=0.01):
        super().__init__(config, 0)
        self.script = script or {}
        self.default_duration = default_duration

    def message_delay(self):
        return 0.0

    def attempt(self, saga_id, operation, number):
        duration, success = self.script.get((saga_id, operation, number),
                                            (self.default_duration, True))
        if self.config.timeout is not None and duration > self.config.timeout:
            return Attempt(False, "timeout", self.config.timeout)
        return Attempt(success, "success" if success else "failure", duration)

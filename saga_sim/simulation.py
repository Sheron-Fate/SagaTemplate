import simpy
import random

from .config import Config
from .domain import Saga, TERMINAL
from .metrics import summarize
from .orchestrator import Orchestrator
from .randomness import Randomness, derived_seed
from .inventory import Inventory
from .service import Service


class Simulation:
    def __init__(self, config=None, seed=20261130, randomness=None, trace=False):
        self.config = config or Config()
        self.seed = seed
        self.env = simpy.Environment()
        self.random = randomness or Randomness(self.config, seed)
        self.trace_enabled = trace
        self.events = []
        self.sagas = []
        self.key_random = random.Random(derived_seed(seed, "inventory-keys"))
        self.inventory = Inventory(self)
        self.services = [Service(self, i) for i in range(4)]
        self.orchestrator = Orchestrator(self)

    def log(self, saga, event, operation=None, attempt=None, **extra):
        if self.trace_enabled:
            self.events.append({"time_s": self.env.now, "saga_id": saga.id, "event": event,
                                "status": saga.status.value, "operation": operation,
                                "attempt": attempt, **extra})

    def submit(self):
        saga = Saga(len(self.sagas) + 1, self.env.now)
        saga.inventory_key = self.key_random.randrange(self.config.inventory_keys)
        self.sagas.append(saga)
        self.env.process(self.orchestrator.run(saga))
        return saga

    def source(self):
        while True:
            delay = self.random.interarrival()
            if self.env.now + delay >= self.config.horizon:
                return
            yield self.env.timeout(delay)
            self.submit()

    def run(self, arrivals=None, drain=False, drain_limit=3600.0):
        if arrivals is None:
            self.env.process(self.source())
        else:
            times = tuple(arrivals)
            if any(t < 0 or t >= self.config.horizon for t in times) or list(times) != sorted(times):
                raise ValueError("Arrival times must be ordered and inside [0, horizon)")

            def scheduled():
                for time in times:
                    yield self.env.timeout(time - self.env.now)
                    self.submit()
            self.env.process(scheduled())
        self.env.run(until=self.config.horizon)
        horizon_result = summarize(self)
        if not drain:
            return horizon_result
        if drain_limit <= 0:
            raise ValueError("drain_limit must be positive")
        # No arrivals remain; bounded drain avoids hangs for permanent Delivery failures.
        self.env.run(until=self.config.horizon + drain_limit)
        result = summarize(self)
        result["horizon_counts"] = horizon_result["counts"]
        result["services"] = horizon_result["services"]
        result["drain_complete"] = all(s.status in TERMINAL for s in self.sagas)
        result["mode"] = "drained_cohort"
        return result

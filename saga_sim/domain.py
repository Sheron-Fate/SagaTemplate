from dataclasses import dataclass, field
from enum import Enum


class Status(str, Enum):
    STARTED = "STARTED"
    RUNNING = "RUNNING"
    COMPENSATING = "COMPENSATING"
    COMPLETED = "COMPLETED"
    COMPENSATED = "COMPENSATED"
    FAILED = "FAILED"


TERMINAL = {Status.COMPLETED, Status.COMPENSATED, Status.FAILED}


@dataclass(slots=True)
class Saga:
    id: int
    arrival: float
    status: Status = Status.STARTED
    end: float | None = None
    first_effect: float | None = None
    failure_detected: float | None = None
    created: bool = False
    cancelled: bool = False
    reserved: bool = False
    paid: bool = False
    delivery: bool = False
    delivery_retries: int = 0
    compensation_retries: int = 0
    applied: set[str] = field(default_factory=set)
    inventory_key: int = 0
    lock_request: object = None
    lock_wait_started: float | None = None
    lock_wait_s: float = 0.0
    stale_writes: int = 0
    dirty_reads: int = 0
    inconsistent_writes: int = 0
    reservation_before: int = 0
    reservation_version: int = 0

    def apply(self, operation: str, now: float):
        if operation in self.applied:
            return False
        if operation == "T1":
            self.created = True
        elif operation == "T2":
            self.reserved = True
        elif operation == "T3":
            self.paid = True
        elif operation == "T4":
            self.delivery = True
        elif operation == "C2":
            self.reserved = False
        elif operation == "C1":
            self.cancelled = True
        else:
            raise ValueError(operation)
        self.applied.add(operation)
        if operation.startswith("T") and self.first_effect is None:
            self.first_effect = now
        return True


@dataclass(frozen=True, slots=True)
class Attempt:
    success: bool
    reason: str
    duration: float

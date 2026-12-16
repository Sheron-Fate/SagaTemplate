"""Shared reservation aggregate: snapshot compensation vs semantic isolation.

Each order reserves one unit; Delivery consumes that reservation. This is a
counter of outstanding reservations, not finite warehouse stock. The audit
ledger observes effects, and is never consulted to prevent a conflict.
"""
from dataclasses import dataclass, field

import simpy

from .domain import Status


@dataclass
class Record:
    reservations: int = 0
    version: int = 0
    owners: set = field(default_factory=set)


class Inventory:
    def __init__(self, model):
        self.model = model
        self.records = [Record() for _ in range(model.config.inventory_keys)]
        self.locks = [simpy.Resource(model.env, capacity=1)
                      for _ in self.records]

    def acquire(self, saga):
        if self.model.config.isolation != "semantic":
            return
        lock = self.locks[saga.inventory_key]
        saga.lock_wait_started = self.model.env.now
        saga.lock_request = lock.request()
        self.model.log(saga, "semantic_lock_requested", inventory_key=saga.inventory_key)
        yield saga.lock_request
        saga.lock_wait_s = self.model.env.now - saga.lock_wait_started
        self.model.log(saga, "semantic_lock_acquired", wait_s=saga.lock_wait_s)

    def release(self, saga):
        if saga.lock_request is not None:
            self.locks[saga.inventory_key].release(saga.lock_request)
            saga.lock_request = None
            self.model.log(saga, "semantic_lock_released")

    def read(self, saga, operation):
        if self.model.config.isolation == "isolated" or operation not in ("T2", "C2", "T4"):
            return None
        record = self.records[saga.inventory_key]
        if self.model.config.isolation == "semantic":
            assert saga.lock_request in self.locks[saga.inventory_key].users
        # A foreign reservation is still compensable until its payment commits.
        dirty = any(not self.model.sagas[owner - 1].paid
                    for owner in record.owners if owner != saga.id)
        saga.dirty_reads += int(dirty)
        self.model.log(saga, "inventory_read", operation,
                       inventory_key=saga.inventory_key, value=record.reservations,
                       version=record.version, dirty=dirty)
        return record.reservations, record.version

    def commit(self, saga, operation, snapshot):
        if snapshot is None or operation in saga.applied:
            return
        record = self.records[saga.inventory_key]
        value, version = snapshot
        stale = operation == "C2" and saga.reservation_version != version
        saga.stale_writes += int(stale)
        # All local operations are atomic. The baseline intentionally restores
        # a before-image on C2: another saga can change the record between T2
        # and C2. A semantic lock protects that whole interval. The audit ledger
        # does not repair errors or turn the baseline into commutative updates.
        if operation == "T2":
            saga.reservation_before = value
            saga.reservation_version = version + 1
            record.reservations = value + 1
        elif operation == "C2":
            record.reservations = saga.reservation_before
        else:
            record.reservations = value - 1
        record.version += 1
        if operation == "T2":
            record.owners.add(saga.id)
        else:
            record.owners.discard(saga.id)
        saga.inconsistent_writes += int(record.reservations != len(record.owners))
        self.model.log(saga, "inventory_write", operation,
                       inventory_key=saga.inventory_key, value=record.reservations,
                       expected=len(record.owners), stale=stale)

    def result(self, cohort):
        now = self.model.env.now
        waiting = [s for s in cohort if s.lock_request is not None
                   and not s.lock_request.triggered]
        waiting_ids = {s.id for s in waiting}
        waits = [s.lock_wait_s if s.id not in waiting_ids else now - s.lock_wait_started
                 for s in cohort if s.lock_wait_started is not None]
        errors = [abs(r.reservations - len(r.owners)) for r in self.records]
        return {
            "stale_writes": sum(s.stale_writes for s in cohort),
            "dirty_reads": sum(s.dirty_reads for s in cohort),
            "inconsistent_writes": sum(s.inconsistent_writes for s in cohort),
            "conflicted_sagas": sum(s.stale_writes > 0 for s in cohort),
            "mean_lock_wait_s": sum(waits) / len(waits) if waits else 0.0,
            "lock_wait_samples": len(waits),
            "waiting_at_horizon": len(waiting),
            "retained_failed_locks": sum(s.status == Status.FAILED and s.lock_request is not None
                                         for s in self.model.sagas),
            "held_locks": sum(len(lock.users) for lock in self.locks),
            "inconsistent_keys": sum(e > 0 for e in errors),
            "absolute_reservation_error": sum(errors),
            "recorded_reservations": sum(r.reservations for r in self.records),
            "expected_reservations": sum(len(r.owners) for r in self.records),
        }

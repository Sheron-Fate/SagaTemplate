from .domain import Status, TERMINAL


class Orchestrator:
    def __init__(self, model):
        self.model = model

    def transition(self, saga, status):
        assert saga.status not in TERMINAL
        if status == Status.COMPENSATING:
            assert not saga.paid
        saga.status = status
        if status in TERMINAL:
            saga.end = self.model.env.now
            # An unresolved reservation quarantines this key. No automatic recovery
            # is assumed after exhausting compensation attempts.
            if not saga.reserved or status == Status.COMPLETED:
                self.model.inventory.release(saga)
        self.model.log(saga, "transition")

    def run(self, saga):
        self.model.log(saga, "created")
        self.transition(saga, Status.RUNNING)
        for index in range(4):
            if index == 1:
                yield self.model.env.process(self.model.inventory.acquire(saga))
            number = 1
            while True:
                success = yield self.model.env.process(
                    self.model.services[index].execute(saga, f"T{index + 1}", number))
                if success:
                    break
                if index < 3:
                    saga.failure_detected = self.model.env.now
                    self.transition(saga, Status.COMPENSATING)
                    yield self.model.env.process(self.compensate(saga, index))
                    return
                yield self.model.env.timeout(self.model.config.retry_delay)
                saga.delivery_retries += 1
                number += 1
        self.transition(saga, Status.COMPLETED)

    def compensate(self, saga, completed_steps):
        for index in reversed(range(completed_steps)):
            for number in range(1, self.model.config.retries + 2):
                if number > 1:
                    yield self.model.env.timeout(self.model.config.retry_delay)
                    saga.compensation_retries += 1
                success = yield self.model.env.process(
                    self.model.services[index].execute(saga, f"C{index + 1}", number))
                if success:
                    break
            else:
                self.transition(saga, Status.FAILED)
                return
        self.transition(saga, Status.COMPENSATED)

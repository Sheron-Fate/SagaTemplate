import simpy

from .metrics import ResourceMetrics


class Service:
    def __init__(self, model, index):
        self.model = model
        self.env = model.env
        self.resource = simpy.Resource(self.env, capacity=model.config.channels[index])
        self.metrics = ResourceMetrics(model.config.warmup, model.config.horizon,
                                       model.config.channels[index])

    def execute(self, saga, operation, attempt_number):
        model, env, metrics = self.model, self.env, self.metrics
        yield env.timeout(model.random.message_delay())
        queued_at = env.now
        with self.resource.request() as request:
            was_queued = not request.triggered
            if was_queued:
                metrics.change(env.now, queued=1)
                model.log(saga, "queued", operation, attempt_number)
            yield request
            metrics.acquired(env.now, env.now - queued_at, was_queued)
            model.log(saga, "service_started", operation, attempt_number)
            if operation in saga.applied:
                # Already committed business effects are not repeated.
                success, reason = True, "duplicate"
            else:
                outcome = model.random.attempt(saga.id, operation, attempt_number)
                yield env.timeout(outcome.duration)
                success, reason = outcome.success, outcome.reason
                if success:
                    # The local read and write commit atomically (no yield).
                    snapshot = model.inventory.read(saga, operation)
                    model.inventory.commit(saga, operation, snapshot)
                    saga.apply(operation, env.now)
                elif reason == "timeout" and model.config.warmup <= env.now < model.config.horizon:
                    metrics.timeouts += 1
            model.log(saga, "service_finished", operation, attempt_number, reason=reason)
            metrics.change(env.now, busy=-1)
        yield env.timeout(model.random.message_delay())
        model.log(saga, "response", operation, attempt_number, reason=reason)
        return success

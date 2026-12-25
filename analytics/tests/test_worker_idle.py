import redis
from finrisk_analytics.worker import run


class IdleRedis:
    def __init__(self):
        self.calls = 0

    def get(self, key):
        return None

    def xread(self, streams, count, block):
        self.calls += 1
        if self.calls == 1:
            raise redis.exceptions.TimeoutError("idle")   # what the real client does when nothing arrives
        raise KeyboardInterrupt                           # then stop the loop


def test_run_survives_an_idle_timeout():
    r = IdleRedis()
    run(r, engine=None)
    assert r.calls == 2


import pytest

from guardrails.rate_limiter import RateLimiter


class FakeClock:
    def __init__(self):
        self.current = 0.0

    def __call__(self):
        return self.current

    def advance(self, seconds):
        self.current += seconds


def test_request_allowed_when_capacity_available():
    clock = FakeClock()

    limiter = RateLimiter(
        max_requests=2,
        window_seconds=60,
        clock=clock,
    )

    waited = limiter.acquire()

    assert waited == 0
    assert limiter.status()["requests_in_window"] == 1


def test_requests_within_limit_are_allowed():
    clock = FakeClock()

    limiter = RateLimiter(
        max_requests=2,
        window_seconds=60,
        clock=clock,
    )

    limiter.acquire()
    limiter.acquire()

    assert limiter.status()["remaining_capacity"] == 0


def test_queued_request_waits_instead_of_being_rejected():
    clock = FakeClock()

    def fake_wait(seconds):
        clock.advance(seconds)

    limiter = RateLimiter(
        max_requests=2,
        window_seconds=60,
        clock=clock,
        wait=fake_wait,
    )

    limiter.acquire()
    limiter.acquire()

    waited = limiter.acquire()

    assert waited == 60
    assert limiter.status()["requests_in_window"] == 1


def test_old_requests_expire_from_window():
    clock = FakeClock()

    limiter = RateLimiter(
        max_requests=2,
        window_seconds=60,
        clock=clock,
    )

    limiter.acquire()
    limiter.acquire()

    clock.advance(60)

    assert limiter.status()["requests_in_window"] == 0


def test_rate_limiter_configuration_validation():
    with pytest.raises(ValueError):
        RateLimiter(max_requests=0)

    with pytest.raises(ValueError):
        RateLimiter(max_requests=2, window_seconds=0)


def test_waiting_time_is_measured():
    clock = FakeClock()

    def fake_wait(seconds):
        clock.advance(seconds)

    limiter = RateLimiter(
        max_requests=1,
        window_seconds=10,
        clock=clock,
        wait=fake_wait,
    )

    limiter.acquire()
    waited = limiter.acquire()

    assert waited == 10

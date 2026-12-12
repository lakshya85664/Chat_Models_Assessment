
import time
from collections import deque
from threading import Condition
from typing import Callable


class RateLimiter:
    """
    Sliding-window rate limiter.

    Requests wait until capacity becomes available.
    They are not rejected merely because the limit is reached.
    """

    def __init__(
        self,
        max_requests: int,
        window_seconds: float = 60.0,
        *,
        clock: Callable[[], float] = time.monotonic,
        wait: Callable[[float], None] = time.sleep,
    ):
        if max_requests < 1:
            raise ValueError("max_requests must be at least 1.")

        if window_seconds <= 0:
            raise ValueError("window_seconds must be positive.")

        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self.clock = clock
        self.wait = wait

        self.timestamps = deque()
        self.condition = Condition()

    def acquire(self) -> float:
        """Wait for capacity and return the time spent waiting."""

        started = self.clock()

        with self.condition:
            while True:
                now = self.clock()

                # Remove requests outside the current sliding window.
                while (
                    self.timestamps
                    and now - self.timestamps[0] >= self.window_seconds
                ):
                    self.timestamps.popleft()

                if len(self.timestamps) < self.max_requests:
                    self.timestamps.append(now)
                    return max(0.0, self.clock() - started)

                wait_seconds = (
                    self.window_seconds
                    - (now - self.timestamps[0])
                )

                self.wait(max(0.0, wait_seconds))

    def status(self) -> dict:
        """Return the current rate-limiter state."""

        with self.condition:
            now = self.clock()

            while (
                self.timestamps
                and now - self.timestamps[0] >= self.window_seconds
            ):
                self.timestamps.popleft()

            return {
                "max_requests": self.max_requests,
                "window_seconds": self.window_seconds,
                "requests_in_window": len(self.timestamps),
                "remaining_capacity": (
                    self.max_requests - len(self.timestamps)
                ),
            }

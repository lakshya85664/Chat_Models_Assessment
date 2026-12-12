
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_PATH = PROJECT_ROOT / "src"

if str(SRC_PATH) not in sys.path:
    sys.path.insert(0, str(SRC_PATH))

from guardrails.rate_limiter import RateLimiter


def main():
    print("=" * 60)
    print("STRETCH TASK - RATE LIMITER WITH QUEUEING")
    print("=" * 60)

    limiter = RateLimiter(
        max_requests=2,
        window_seconds=10,
    )

    for request_number in range(1, 4):
        print(f"\nRequest {request_number} waiting for capacity...")

        waited = limiter.acquire()

        print(f"Request {request_number} admitted.")
        print(f"Wait time: {waited:.2f} seconds")
        print(f"Limiter status: {limiter.status()}")

    print("\nSTRETCH TASK COMPLETED")


if __name__ == "__main__":
    main()

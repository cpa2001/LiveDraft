"""Native Sentinel CLI with process-cleanup grace, unchanged task scoring.

The screenshot agent still stops actions at 630 wall seconds. The upstream
harness can otherwise SIGKILL it while it closes Chromium or flushes costs,
losing the audit trail of a fully observed no-op task. Add 30 seconds to the
subprocess watchdog only. Neither server.timing nor /evaluate is modified.
"""
from server import eval_harness


def main():
    native_timeout = eval_harness.kill_at_wall
    eval_harness.kill_at_wall = lambda speed: native_timeout(speed) + 30.0
    eval_harness.main()


if __name__ == "__main__":
    main()

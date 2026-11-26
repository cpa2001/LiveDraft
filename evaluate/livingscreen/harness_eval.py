"""Evaluate full LiveStar task execution with native instructions and tools."""
from .streaming_eval import main


if __name__ == '__main__':
    main(harness=True)

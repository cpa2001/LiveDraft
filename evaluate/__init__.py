"""Evaluation package.

Run entry points from the repository root:  python -m evaluate.<package>.<module>
(or from anywhere with PYTHONPATH=<repo>). Layout and what was removed: evaluate/README.md.
"""
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

# inference/ is an HF remote-code directory, not a package; its modules are imported by
# bare name (streaming_config, online_transcript, ...). This is the only sys.path edit.
_INFERENCE = str(REPO_ROOT / "inference")
if _INFERENCE not in sys.path:
    sys.path.insert(0, _INFERENCE)

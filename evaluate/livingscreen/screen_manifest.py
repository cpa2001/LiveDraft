"""Freeze LivingScreen `watch` screenshots as a causal frame manifest.

The LiveStar client consumes `inference.streaming_arrival` manifests. A watch
recording is a list of base64 PNG screenshots taken at a nominal `fps`; each one
becomes a frame whose evidence time equals its scheduled sample time.
"""

import base64
import hashlib
import json
from pathlib import Path


def write_screen_manifest(frames_b64, out_dir, video_id, fps):
    """Write PNGs and `<out_dir>/frame_manifest.jsonl`; return the manifest path."""
    if not frames_b64:
        raise ValueError("a watch recording needs at least one frame")
    out_dir = Path(out_dir).resolve()
    frame_dir = out_dir / "frames" / video_id
    frame_dir.mkdir(parents=True, exist_ok=True)
    lines = []
    for i, frame in enumerate(frames_b64):
        payload = base64.b64decode(frame)
        path = frame_dir / f"{i:06d}.png"
        path.write_bytes(payload)
        t = i / fps
        lines.append(json.dumps({
            "video_id": video_id, "frame_id": f"{i:06d}", "path": str(path),
            "image_sha256": hashlib.sha256(payload).hexdigest(),
            "sample_time": t, "evidence_source_time": t, "scheduled_arrival_offset": t,
            "source_start": 0.0, "source_end": len(frames_b64) / fps,
            "input_fps": float(fps), "playback_rate": 1.0, "source_frame_index": i,
        }))
    manifest = out_dir / "frame_manifest.jsonl"
    manifest.write_text("\n".join(lines) + "\n")
    return manifest

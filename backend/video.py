"""Video support for the PII masking pipeline.

Flow: probe -> extract frames -> redact frames (reusing redact_process_pool,
which groups near-identical frames and only runs detection on a master frame
per group) -> re-encode the redacted frames back into a video, muxing the
original audio track back in.

ffmpeg / ffprobe are invoked as subprocesses (no Python bindings needed).
"""
import json
import logging
import os
import shutil
import subprocess

logger = logging.getLogger(__name__)

# Container extensions we accept as video input
VIDEO_EXTENSIONS = {".mp4", ".mov", ".webm", ".mkv", ".avi", ".m4v"}

# Guardrails (overridable via env). Enforced before processing.
MAX_VIDEO_SECONDS = float(os.getenv("MAX_VIDEO_SECONDS", "120"))      # 2 minutes
MAX_VIDEO_PIXELS = int(os.getenv("MAX_VIDEO_PIXELS", str(1920 * 1080)))  # 1080p
# Frames extracted/encoded per second of video. Lower = faster/cheaper.
DEFAULT_FPS = float(os.getenv("VIDEO_FPS", "0"))  # 0 = use source fps


class VideoError(Exception):
    """Raised for invalid/unsupported video input or ffmpeg failures."""


def is_video(filename):
    return os.path.splitext(filename)[1].lower() in VIDEO_EXTENSIONS


def _run(cmd):
    """Run a subprocess, raising VideoError with stderr on failure."""
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise VideoError(f"{cmd[0]} failed: {proc.stderr.strip()[:500]}")
    return proc.stdout


def probe_video(path):
    """Return dict with duration, width, height, fps, has_audio."""
    out = _run([
        "ffprobe", "-v", "error", "-print_format", "json",
        "-show_format", "-show_streams", path,
    ])
    data = json.loads(out)
    streams = data.get("streams", [])
    video_stream = next((s for s in streams if s.get("codec_type") == "video"), None)
    if video_stream is None:
        raise VideoError("No video stream found in input file")

    has_audio = any(s.get("codec_type") == "audio" for s in streams)
    width = int(video_stream.get("width", 0))
    height = int(video_stream.get("height", 0))
    duration = float(data.get("format", {}).get("duration", 0) or 0)

    # fps comes as "30000/1001" etc.
    fps = 0.0
    rate = video_stream.get("avg_frame_rate") or video_stream.get("r_frame_rate") or "0/0"
    try:
        num, den = rate.split("/")
        fps = float(num) / float(den) if float(den) else 0.0
    except (ValueError, ZeroDivisionError):
        fps = 0.0

    return {"duration": duration, "width": width, "height": height,
            "fps": fps, "has_audio": has_audio}


def validate_video(info):
    """Enforce duration/resolution guardrails. Raises VideoError if exceeded."""
    if info["duration"] > MAX_VIDEO_SECONDS:
        raise VideoError(
            f"Video too long: {info['duration']:.0f}s (max {MAX_VIDEO_SECONDS:.0f}s)")
    if info["width"] * info["height"] > MAX_VIDEO_PIXELS:
        raise VideoError(
            f"Video resolution too high: {info['width']}x{info['height']} "
            f"(max {MAX_VIDEO_PIXELS} pixels)")


def extract_frames(path, frames_dir, fps=None):
    """Extract frames as zero-padded PNGs (lossless) into frames_dir.

    Zero-padded names sort chronologically, which the frame-grouping step
    relies on. Returns the fps actually used.
    """
    os.makedirs(frames_dir, exist_ok=True)
    cmd = ["ffmpeg", "-y", "-i", path]
    if fps and fps > 0:
        cmd += ["-vf", f"fps={fps}"]
    cmd += [os.path.join(frames_dir, "frame_%06d.png")]
    _run(cmd)
    n = len([f for f in os.listdir(frames_dir) if f.endswith(".png")])
    if n == 0:
        raise VideoError("No frames were extracted from the video")
    logger.info("Extracted %d frames from %s", n, os.path.basename(path))
    return n


def reassemble_video(redacted_frames_dir, original_path, output_path, fps):
    """Encode redacted frames into a video, muxing original audio if present.

    The redacted frame filenames match the extracted ones, so the same
    zero-padded glob reproduces the original order.
    """
    info = probe_video(original_path)
    frame_rate = fps if (fps and fps > 0) else (info["fps"] or 25)

    cmd = ["ffmpeg", "-y",
           "-framerate", str(frame_rate),
           "-i", os.path.join(redacted_frames_dir, "frame_%06d.png")]

    if info["has_audio"]:
        # Bring in the original audio track and stop at the shorter stream.
        cmd += ["-i", original_path, "-map", "0:v", "-map", "1:a",
                "-c:a", "aac", "-shortest"]

    cmd += ["-c:v", "libx264", "-pix_fmt", "yuv420p", output_path]
    _run(cmd)
    if not os.path.exists(output_path):
        raise VideoError("ffmpeg did not produce an output video")
    logger.info("Reassembled video -> %s (%.2f fps, audio=%s)",
                os.path.basename(output_path), frame_rate, info["has_audio"])
    return output_path

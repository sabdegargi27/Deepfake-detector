"""
Generate audio-visual sync negative samples for AV-sync model training.

Creates desynchronized audio-visual pairs by:
  1. Time-shifting: Offset audio track by 0.5-2.0 seconds relative to video
  2. Audio swapping: Replace audio with audio from a different video
  3. Speed manipulation: Apply slight speed changes to audio only

These synthetic negatives supplement real deepfake datasets (FakeAVCeleb)
to teach the AV-sync model what desynchronization looks like.

Usage:
  python scripts/generate_sync_negatives.py
  python scripts/generate_sync_negatives.py --source-dir data/av_sync_raw/fakeavceleb/real
  python scripts/generate_sync_negatives.py --max-videos 500 --methods shift swap speed
"""

import argparse
import random
import subprocess
import tempfile
from pathlib import Path

from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
AV_SYNC_DIR = DATA_DIR / "av_sync_raw"
OUTPUT_DIR = AV_SYNC_DIR / "sync_negatives"

VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv"}


def get_video_duration(video_path: Path) -> float:
    """Get video duration in seconds using ffprobe."""
    try:
        result = subprocess.run(
            [
                "ffprobe", "-v", "quiet",
                "-show_entries", "format=duration",
                "-of", "csv=p=0",
                str(video_path),
            ],
            capture_output=True, text=True, timeout=10,
        )
        return float(result.stdout.strip())
    except (subprocess.TimeoutExpired, FileNotFoundError, ValueError):
        return 0.0


def has_audio_track(video_path: Path) -> bool:
    """Check if video has an audio stream."""
    try:
        result = subprocess.run(
            [
                "ffprobe", "-v", "quiet",
                "-select_streams", "a",
                "-show_entries", "stream=codec_type",
                "-of", "csv=p=0",
                str(video_path),
            ],
            capture_output=True, text=True, timeout=10,
        )
        return "audio" in result.stdout
    except (subprocess.TimeoutExpired, FileNotFoundError):
        return False


def generate_time_shifted(
    video_path: Path, output_path: Path, shift_seconds: float,
) -> bool:
    """
    Create a desynchronized video by shifting the audio track forward/backward.

    Positive shift = audio plays later than video (lips move before sound).
    Negative shift = audio plays earlier than video (sound before lips).
    """
    try:
        if shift_seconds > 0:
            cmd = [
                "ffmpeg", "-y", "-i", str(video_path),
                "-itsoffset", str(shift_seconds),
                "-i", str(video_path),
                "-map", "0:v", "-map", "1:a",
                "-c:v", "copy", "-c:a", "aac",
                "-shortest",
                str(output_path),
            ]
        else:
            cmd = [
                "ffmpeg", "-y",
                "-itsoffset", str(abs(shift_seconds)),
                "-i", str(video_path),
                "-i", str(video_path),
                "-map", "0:v", "-map", "1:a",
                "-c:v", "copy", "-c:a", "aac",
                "-shortest",
                str(output_path),
            ]

        subprocess.run(
            cmd, capture_output=True, timeout=60, check=True,
        )
        return output_path.exists()
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
        return False


def generate_audio_swap(
    video_path: Path, donor_video: Path, output_path: Path,
) -> bool:
    """Replace a video's audio with audio from a different video."""
    try:
        cmd = [
            "ffmpeg", "-y",
            "-i", str(video_path),
            "-i", str(donor_video),
            "-map", "0:v", "-map", "1:a",
            "-c:v", "copy", "-c:a", "aac",
            "-shortest",
            str(output_path),
        ]
        subprocess.run(
            cmd, capture_output=True, timeout=60, check=True,
        )
        return output_path.exists()
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
        return False


def generate_speed_change(
    video_path: Path, output_path: Path, speed_factor: float,
) -> bool:
    """
    Change audio speed without changing video speed.

    speed_factor > 1.0 = audio plays faster (compressed)
    speed_factor < 1.0 = audio plays slower (stretched)
    """
    try:
        atempo = speed_factor
        if atempo < 0.5:
            atempo = 0.5
        elif atempo > 2.0:
            atempo = 2.0

        cmd = [
            "ffmpeg", "-y", "-i", str(video_path),
            "-filter:a", f"atempo={atempo}",
            "-c:v", "copy",
            "-shortest",
            str(output_path),
        ]
        subprocess.run(
            cmd, capture_output=True, timeout=60, check=True,
        )
        return output_path.exists()
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
        return False


def collect_source_videos(source_dir: Path, max_videos: int | None = None) -> list[Path]:
    """Collect video files that have audio tracks."""
    videos = []
    for f in sorted(source_dir.rglob("*")):
        if f.suffix.lower() in VIDEO_EXTS and has_audio_track(f):
            duration = get_video_duration(f)
            if duration >= 2.0:
                videos.append(f)

    if max_videos and len(videos) > max_videos:
        random.shuffle(videos)
        videos = videos[:max_videos]

    return videos


def main():
    parser = argparse.ArgumentParser(
        description="Generate AV-sync negative samples",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Methods:\n"
            "  shift  — Time-shift audio by 0.5-2.0 seconds\n"
            "  swap   — Replace audio with audio from a different video\n"
            "  speed  — Apply speed changes to audio only (0.8x or 1.2x)\n"
        ),
    )
    parser.add_argument(
        "--source-dir", type=str, default=None,
        help="Directory containing real videos (default: av_sync_raw/fakeavceleb/real)",
    )
    parser.add_argument(
        "--output-dir", type=str, default=None,
        help="Output directory for generated negatives",
    )
    parser.add_argument(
        "--max-videos", type=int, default=200,
        help="Maximum number of source videos to process (default: 200)",
    )
    parser.add_argument(
        "--methods", nargs="+", choices=["shift", "swap", "speed"],
        default=["shift", "swap", "speed"],
        help="Negative generation methods to use (default: all)",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed")

    args = parser.parse_args()
    random.seed(args.seed)

    source_dir = Path(args.source_dir) if args.source_dir else AV_SYNC_DIR / "fakeavceleb" / "real"
    output_dir = Path(args.output_dir) if args.output_dir else OUTPUT_DIR

    if not source_dir.exists():
        print(f"Source directory not found: {source_dir}")
        print("Please download FakeAVCeleb first:")
        print("  python scripts/download_av_dataset.py --dataset fakeavceleb")
        return

    print("=" * 60)
    print("Generating AV-Sync Negative Samples")
    print("=" * 60)
    print(f"  Source: {source_dir}")
    print(f"  Output: {output_dir}")
    print(f"  Methods: {', '.join(args.methods)}")
    print()

    # Check ffmpeg availability
    try:
        subprocess.run(["ffmpeg", "-version"], capture_output=True, check=True)
    except FileNotFoundError:
        print("ERROR: ffmpeg not found. Install it:")
        print("  macOS: brew install ffmpeg")
        print("  Ubuntu: sudo apt install ffmpeg")
        return

    videos = collect_source_videos(source_dir, args.max_videos)
    if not videos:
        print("  No suitable videos found (need >=2s with audio track).")
        return

    print(f"  Found {len(videos)} source videos")
    print()

    for method in args.methods:
        method_dir = output_dir / method
        method_dir.mkdir(parents=True, exist_ok=True)

    generated = {"shift": 0, "swap": 0, "speed": 0}

    if "shift" in args.methods:
        print("  Generating time-shifted negatives...")
        shift_dir = output_dir / "shift"
        for video in tqdm(videos, desc="  Time-shift"):
            shift = random.choice([-1.5, -1.0, -0.5, 0.5, 1.0, 1.5, 2.0])
            out_name = f"{video.stem}_shift{shift:+.1f}s.mp4"
            out_path = shift_dir / out_name
            if not out_path.exists():
                if generate_time_shifted(video, out_path, shift):
                    generated["shift"] += 1

    if "swap" in args.methods:
        print("  Generating audio-swapped negatives...")
        swap_dir = output_dir / "swap"
        shuffled = videos[:]
        random.shuffle(shuffled)
        pairs = list(zip(videos, shuffled[1:] + shuffled[:1]))
        for video, donor in tqdm(pairs, desc="  Audio-swap"):
            if video == donor:
                continue
            out_name = f"{video.stem}_swap_{donor.stem}.mp4"
            out_path = swap_dir / out_name
            if not out_path.exists():
                if generate_audio_swap(video, donor, out_path):
                    generated["swap"] += 1

    if "speed" in args.methods:
        print("  Generating speed-changed negatives...")
        speed_dir = output_dir / "speed"
        for video in tqdm(videos, desc="  Speed-change"):
            factor = random.choice([0.8, 0.85, 1.15, 1.2])
            out_name = f"{video.stem}_speed{factor:.2f}x.mp4"
            out_path = speed_dir / out_name
            if not out_path.exists():
                if generate_speed_change(video, out_path, factor):
                    generated["speed"] += 1

    print()
    print("  Generation complete:")
    for method, count in generated.items():
        if method in args.methods:
            print(f"    {method}: {count} videos")
    print(f"\n  Output: {output_dir}")


if __name__ == "__main__":
    main()

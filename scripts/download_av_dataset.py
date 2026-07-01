"""
Download audio-visual deepfake detection datasets.

Supports:
  - FakeAVCeleb: 25K videos with audio-only, visual-only, and both fakes
  - DFDC subset: Extract audio-bearing videos from existing DFDC download

Usage:
  python scripts/download_av_dataset.py --dataset fakeavceleb
  python scripts/download_av_dataset.py --dataset dfdc-av
  python scripts/download_av_dataset.py --dataset all

FakeAVCeleb: https://github.com/DASH-Lab/FakeAVCeleb
"""

import argparse
import json
import shutil
import subprocess
from pathlib import Path

import requests
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
AV_SYNC_DIR = DATA_DIR / "av_sync_raw"

FAKEAVCELEB_INFO_URL = "https://api.github.com/repos/DASH-Lab/FakeAVCeleb"


def download_file(url: str, dest: Path, chunk_size: int = 8192):
    """Download a file with a progress bar."""
    resp = requests.get(url, stream=True, timeout=120)
    resp.raise_for_status()
    total = int(resp.headers.get("content-length", 0))

    with open(dest, "wb") as f, tqdm(
        total=total, unit="B", unit_scale=True, desc=dest.name
    ) as bar:
        for chunk in resp.iter_content(chunk_size=chunk_size):
            f.write(chunk)
            bar.update(len(chunk))


def download_fakeavceleb():
    """
    Set up FakeAVCeleb dataset.

    FakeAVCeleb requires requesting access via the official repository.
    This function creates the expected directory structure and provides
    instructions for obtaining the data.
    """
    print("=" * 60)
    print("FakeAVCeleb — Multi-Modal Deepfake Dataset")
    print("=" * 60)
    print("  25K videos with audio and visual deepfakes")
    print("  Categories: real, fake_audio, fake_visual, fake_both")
    print("  Manipulation methods: SV2TTS, Wav2Lip, FSGAN, FaceSwap")
    print()

    fav_dir = AV_SYNC_DIR / "fakeavceleb"
    fav_dir.mkdir(parents=True, exist_ok=True)

    for subdir in ["real", "fake_audio", "fake_visual", "fake_both"]:
        (fav_dir / subdir).mkdir(exist_ok=True)

    readme = fav_dir / "README.txt"
    readme.write_text(
        "FakeAVCeleb Dataset\n"
        "=" * 40 + "\n\n"
        "This dataset requires requesting access from the authors.\n\n"
        "Steps to obtain:\n"
        "  1. Visit https://github.com/DASH-Lab/FakeAVCeleb\n"
        "  2. Fill out the access request form linked in the README\n"
        "  3. Download the dataset and place files as follows:\n\n"
        "Directory structure:\n"
        "  fakeavceleb/\n"
        "    real/           — Real videos with natural audio\n"
        "    fake_audio/     — Real video + synthesized audio (SV2TTS)\n"
        "    fake_visual/    — Manipulated video + real audio (FSGAN/FaceSwap)\n"
        "    fake_both/      — Both audio and visual manipulated (Wav2Lip)\n\n"
        "Supported formats: .mp4, .avi, .mov, .mkv\n\n"
        "After placing data, run:\n"
        "  python scripts/generate_sync_negatives.py\n"
        "  python -m deepfake_detector.training.train_av_sync\n"
    )

    print("  FakeAVCeleb requires manual access request.")
    print()
    print("  Steps:")
    print("    1. Visit https://github.com/DASH-Lab/FakeAVCeleb")
    print("    2. Fill out the Google Form to request access")
    print("    3. Download and place videos in:")
    print(f"       {fav_dir}/real/")
    print(f"       {fav_dir}/fake_audio/")
    print(f"       {fav_dir}/fake_visual/")
    print(f"       {fav_dir}/fake_both/")
    print()
    print(f"  Directory structure created at: {fav_dir}")


def setup_dfdc_av():
    """
    Extract audio-bearing videos from existing DFDC download for AV-sync training.

    Requires DFDC to already be downloaded via `scripts/download_dataset.py --dataset dfdc`.
    Copies videos that have audio tracks into the av_sync_raw structure.
    """
    print("=" * 60)
    print("DFDC — Extracting Audio-Visual Subset")
    print("=" * 60)

    dfdc_dir = DATA_DIR / "dfdc_download"
    if not dfdc_dir.exists():
        print("  DFDC not found. Download it first:")
        print("    python scripts/download_dataset.py --dataset dfdc")
        return

    dfdc_av_dir = AV_SYNC_DIR / "dfdc_av"
    dfdc_av_dir.mkdir(parents=True, exist_ok=True)
    (dfdc_av_dir / "real").mkdir(exist_ok=True)
    (dfdc_av_dir / "fake").mkdir(exist_ok=True)

    metadata_files = list(dfdc_dir.rglob("metadata.json"))
    if not metadata_files:
        print("  No DFDC metadata found. Scanning for videos with audio tracks...")
        _scan_videos_for_audio(dfdc_dir, dfdc_av_dir)
        return

    total_copied = 0
    for meta_path in metadata_files:
        with open(meta_path) as f:
            metadata = json.load(f)

        video_dir = meta_path.parent
        for filename, info in metadata.items():
            src = video_dir / filename
            if not src.exists():
                continue

            if not _has_audio_track(src):
                continue

            label = "fake" if info.get("label") == "FAKE" else "real"
            dest = dfdc_av_dir / label / filename
            if not dest.exists():
                shutil.copy2(src, dest)
                total_copied += 1

    print(f"  Copied {total_copied} audio-bearing videos to {dfdc_av_dir}")


def _has_audio_track(video_path: Path) -> bool:
    """Check if a video file contains an audio stream using ffprobe."""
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


def _scan_videos_for_audio(source_dir: Path, dest_dir: Path):
    """Scan a directory for videos with audio and copy them."""
    video_exts = {".mp4", ".avi", ".mov", ".mkv"}
    videos = [f for f in source_dir.rglob("*") if f.suffix.lower() in video_exts]

    copied = 0
    for video in tqdm(videos[:500], desc="Scanning for audio tracks"):
        if _has_audio_track(video):
            dest = dest_dir / "real" / video.name
            if not dest.exists():
                shutil.copy2(video, dest)
                copied += 1

    print(f"  Found and copied {copied} videos with audio tracks")


def main():
    parser = argparse.ArgumentParser(
        description="Download audio-visual deepfake detection datasets",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  python scripts/download_av_dataset.py --dataset fakeavceleb\n"
            "  python scripts/download_av_dataset.py --dataset dfdc-av\n"
            "  python scripts/download_av_dataset.py --dataset all\n"
        ),
    )
    parser.add_argument(
        "--dataset",
        choices=["fakeavceleb", "dfdc-av", "all"],
        default="fakeavceleb",
        help="Dataset to set up (default: fakeavceleb)",
    )

    args = parser.parse_args()

    if args.dataset in ("fakeavceleb", "all"):
        download_fakeavceleb()
    if args.dataset in ("dfdc-av", "all"):
        setup_dfdc_av()

    print("\n" + "=" * 60)
    print("Next steps:")
    print("  1. Place FakeAVCeleb data (after access granted)")
    print("  2. Generate sync negatives:")
    print("     python scripts/generate_sync_negatives.py")
    print("  3. Train AV-sync model:")
    print("     python -m deepfake_detector.training.train_av_sync")
    print("=" * 60)


if __name__ == "__main__":
    main()

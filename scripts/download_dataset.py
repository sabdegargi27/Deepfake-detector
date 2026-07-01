"""
Download and prepare deepfake detection datasets.

Supports:
  - 140k-faces: 140K real/fake face images from Hugging Face (RECOMMENDED — no auth required)
  - diverse-faces: OpenRL/DeepFakeFace — diffusion + face-swap fakes (no auth required)
  - FaceForensics++ (requires access — download script received via email)
  - DFDC Preview (via Kaggle API)
  - A smaller sample dataset for quick prototyping

Usage:
  python scripts/download_dataset.py --dataset 140k-faces
  python scripts/download_dataset.py --dataset diverse-faces
  python scripts/download_dataset.py --dataset diverse-faces --max-images 5000
  python scripts/download_dataset.py --dataset ff++ --ff-script /path/to/faceforensics_download_v4.py
  python scripts/download_dataset.py --dataset dfdc
  python scripts/download_dataset.py --dataset sample

140k-faces: https://huggingface.co/datasets/yashduhan/DeepFakeDetection
diverse-faces: https://huggingface.co/datasets/OpenRL/DeepFakeFace
FF++ access: https://github.com/ondyari/FaceForensics
DFDC access: https://www.kaggle.com/c/deepfake-detection-challenge
"""

import argparse
import json
import os
import random
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import requests
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"

SAMPLE_DATASET_URL = (
    "https://github.com/ondyari/FaceForensics/raw/master/dataset/sample_data.zip"
)
DATASET_140K_URL = (
    "https://huggingface.co/datasets/yashduhan/DeepFakeDetection/resolve/main/DeepFakeDetection.zip"
)

DFF_BASE_URL = "https://huggingface.co/datasets/OpenRL/DeepFakeFace/resolve/main"
DFF_ZIPS = {
    "wiki": f"{DFF_BASE_URL}/wiki.zip",
    "inpainting": f"{DFF_BASE_URL}/inpainting.zip",
    "insight": f"{DFF_BASE_URL}/insight.zip",
    "text2img": f"{DFF_BASE_URL}/text2img.zip",
}
DFF_METHODS = ["inpainting", "insight", "text2img"]

FF_METHODS = ["Deepfakes", "Face2Face", "FaceSwap", "NeuralTextures"]
FF_COMPRESSIONS = ["c0", "c23", "c40"]


def download_file(url: str, dest: Path):
    """Download a file with a progress bar."""
    resp = requests.get(url, stream=True, timeout=60)
    resp.raise_for_status()
    total = int(resp.headers.get("content-length", 0))

    with open(dest, "wb") as f, tqdm(
        total=total, unit="B", unit_scale=True, desc=dest.name
    ) as bar:
        for chunk in resp.iter_content(chunk_size=8192):
            f.write(chunk)
            bar.update(len(chunk))


# ── Sample dataset ──────────────────────────────────────────────────────────


def download_sample_dataset():
    """Download a small sample dataset for quick prototyping / CI."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    zip_path = RAW_DIR / "sample_data.zip"

    if zip_path.exists():
        print(f"Sample zip already exists at {zip_path}, skipping download.")
    else:
        print("Downloading sample dataset...")
        try:
            download_file(SAMPLE_DATASET_URL, zip_path)
        except Exception as e:
            print(f"Download failed: {e}")
            print(
                "\nFalling back to creating a placeholder dataset structure.\n"
                "You can manually place images into data/raw/real/ and data/raw/fake/"
            )
            _create_placeholder_structure()
            return

    print("Extracting...")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(RAW_DIR)
    print(f"Extracted to {RAW_DIR}")


# ── 140k Real and Fake Faces (Hugging Face) ─────────────────────────────────


def download_140k_faces():
    """
    Download the 140k Real and Fake Faces dataset from Hugging Face.

    No authentication required. Contains 70k real + 70k fake face images,
    already split into train/val/test at 256x256. Since these are already
    face crops, MTCNN preprocessing is NOT needed — images go directly into
    data/{train,val,test}/{real,fake}/.
    """
    print("=" * 60)
    print("140k Real and Fake Faces (Hugging Face)")
    print("=" * 60)
    print("  70,000 real faces + 70,000 fake (StyleGAN-generated) faces")
    print("  Pre-split: 112K train / 14K val / 14K test")
    print("  Download size: ~4 GB")
    print()

    zip_path = DATA_DIR / "DeepFakeDetection.zip"

    if zip_path.exists():
        print(f"Zip already exists at {zip_path}, skipping download.")
    else:
        print("Downloading from Hugging Face (this will take a while)...")
        try:
            download_file(DATASET_140K_URL, zip_path)
        except Exception as e:
            print(f"\nDownload failed: {e}")
            print("You can manually download from:")
            print(f"  {DATASET_140K_URL}")
            print(f"And place the zip at: {zip_path}")
            return

    print("\nExtracting (this may take a few minutes)...")
    extract_dir = DATA_DIR / "_140k_extract"
    extract_dir.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(extract_dir)

    from deepfake_detector.data.dataset_adapters import adapt_140k_faces

    adapt_140k_faces(extract_root=extract_dir, output_data_dir=DATA_DIR)

    print("\nDataset ready! Faces are already extracted — skip preprocessing.")
    print("Proceed directly to training:")
    print("  python -m deepfake_detector.training.train")


# ── OpenRL/DeepFakeFace (Diverse Faces) ──────────────────────────────────────


def download_diverse_faces(
    methods: list[str] | None = None,
    max_images: int | None = None,
):
    """
    Download the OpenRL/DeepFakeFace dataset from Hugging Face.

    No authentication required. Contains 120K images across 4 categories:
      - wiki/       — 30K real celebrity faces (IMDB-WIKI)
      - inpainting/ — 30K Stable Diffusion Inpainting (AI-edited faces)
      - insight/    — 30K InsightFace (face-swap)
      - text2img/   — 30K Stable Diffusion V1.5 (text-to-image generated)

    This dataset covers manipulation types that the 140k-faces (StyleGAN-only)
    dataset misses: AI editing, face-swapping, and diffusion generation.
    """
    if methods is None:
        methods = DFF_METHODS

    print("=" * 60)
    print("OpenRL/DeepFakeFace — Diverse Manipulation Types")
    print("=" * 60)
    print("  30K real faces (IMDB-WIKI) + 30K per fake method")
    print(f"  Methods: {', '.join(methods)}")
    print("  Manipulation types:")
    print("    - inpainting: Stable Diffusion Inpainting (AI-edited faces)")
    print("    - insight:    InsightFace (face-swap)")
    print("    - text2img:   Stable Diffusion V1.5 (text-to-image generated)")
    print()

    extract_dir = DATA_DIR / "_dff_extract"
    extract_dir.mkdir(parents=True, exist_ok=True)

    zips_to_download = {"wiki": DFF_ZIPS["wiki"]}
    for method in methods:
        if method in DFF_ZIPS:
            zips_to_download[method] = DFF_ZIPS[method]
        else:
            print(f"  Warning: unknown method '{method}', skipping")

    for name, url in zips_to_download.items():
        zip_path = DATA_DIR / f"dff_{name}.zip"
        if zip_path.exists():
            print(f"  {name}.zip already exists, skipping download.")
        else:
            print(f"  Downloading {name}.zip (~1.2 GB)...")
            try:
                download_file(url, zip_path)
            except Exception as e:
                print(f"  Download failed for {name}: {e}")
                print(f"  You can manually download from: {url}")
                continue

        dest = extract_dir / name
        if dest.exists() and any(dest.rglob("*.jpg")) or any(dest.rglob("*.png")):
            print(f"  {name}/ already extracted, skipping.")
        else:
            print(f"  Extracting {name}.zip...")
            with zipfile.ZipFile(zip_path, "r") as zf:
                zf.extractall(extract_dir)

    from deepfake_detector.data.dataset_adapters import adapt_deepfakeface

    adapt_deepfakeface(
        extract_root=extract_dir,
        output_data_dir=DATA_DIR,
        methods=methods,
        max_images_per_method=max_images,
    )

    print("\nDiverse dataset ready!")
    if max_images:
        print(f"  (Capped to {max_images} images per method)")
    print("Proceed to training:")
    print("  python -m deepfake_detector.training.train --config deepfake_detector/configs/diverse_training.yaml")


# ── FaceForensics++ ─────────────────────────────────────────────────────────


def download_faceforensics(
    ff_script: str | None,
    compression: str,
    methods: list[str],
    max_videos: int | None,
):
    """
    Download FaceForensics++ using the official download script.

    If the script path is not provided, prints instructions and creates
    placeholder directories so the user can manually place data.
    """
    if ff_script is None or not Path(ff_script).exists():
        _print_ff_instructions()
        _create_placeholder_structure()
        return

    ff_script = str(Path(ff_script).resolve())
    ff_download_dir = DATA_DIR / "ff_download"
    ff_download_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print(f"Downloading FaceForensics++ (compression={compression})")
    print("=" * 60)

    # Download original (real) videos
    print("\n[1/2] Downloading original (real) videos...")
    _run_ff_download(ff_script, ff_download_dir, "original", compression)

    # Download manipulated (fake) videos for each method
    for i, method in enumerate(methods, start=2):
        print(f"\n[{i}/{1 + len(methods)}] Downloading {method} (fake) videos...")
        _run_ff_download(ff_script, ff_download_dir, method, compression)

    # Adapt into raw/real and raw/fake
    from deepfake_detector.data.dataset_adapters import adapt_faceforensics

    adapt_faceforensics(
        ff_root=ff_download_dir,
        output_raw_dir=RAW_DIR,
        methods=methods,
        compression=compression,
        max_videos=max_videos,
    )


def _run_ff_download(script_path: str, output_dir: Path, dataset: str, compression: str):
    """Run the official FaceForensics download script for one dataset subset."""
    cmd = [
        sys.executable, script_path,
        str(output_dir),
        "-d", dataset,
        "-c", compression,
        "-t", "videos",
    ]
    print(f"  Running: {' '.join(cmd)}")
    try:
        subprocess.run(cmd, check=True)
    except subprocess.CalledProcessError as e:
        print(f"  Download command failed (exit code {e.returncode}).")
        print("  Make sure the FF++ download script is valid and you have network access.")
    except FileNotFoundError:
        print(f"  Could not find Python or the download script at {script_path}")


def _print_ff_instructions():
    """Print instructions for obtaining FaceForensics++ access."""
    print("=" * 60)
    print("FaceForensics++ Dataset — Access Required")
    print("=" * 60)
    print()
    print("FaceForensics++ requires requesting access:")
    print("  1. Visit https://github.com/ondyari/FaceForensics")
    print("  2. Fill out the Google Form to request access")
    print("  3. You will receive a download script via email (usually 1-3 days)")
    print()
    print("Once you have the download script, re-run this command:")
    print("  python scripts/download_dataset.py --dataset ff++ \\")
    print("      --ff-script /path/to/faceforensics_download_v4.py")
    print()
    print("Or download manually and place videos in:")
    print(f"  {RAW_DIR / 'real'}/   (original videos)")
    print(f"  {RAW_DIR / 'fake'}/   (manipulated videos)")
    print()


# ── DFDC (Kaggle) ───────────────────────────────────────────────────────────


def download_dfdc(max_videos: int | None):
    """
    Download the DFDC preview dataset via the Kaggle API.

    Requires: pip install kaggle, and ~/.kaggle/kaggle.json with API credentials.
    """
    print("=" * 60)
    print("DFDC (DeepFake Detection Challenge) Preview Dataset")
    print("=" * 60)

    if not _check_kaggle_available():
        return

    dfdc_download_dir = DATA_DIR / "dfdc_download"
    dfdc_download_dir.mkdir(parents=True, exist_ok=True)

    print("\nDownloading DFDC preview from Kaggle...")
    print("(This may take a while — the preview is ~5GB)")
    try:
        subprocess.run(
            [
                "kaggle", "competitions", "download",
                "-c", "deepfake-detection-challenge",
                "-p", str(dfdc_download_dir),
            ],
            check=True,
        )
    except subprocess.CalledProcessError:
        print("Kaggle download failed. Make sure you have:")
        print("  1. Accepted competition rules at https://www.kaggle.com/c/deepfake-detection-challenge/rules")
        print("  2. Valid Kaggle API credentials in ~/.kaggle/kaggle.json")
        _create_placeholder_structure()
        return

    # Extract any zip files
    for zf_path in dfdc_download_dir.glob("*.zip"):
        print(f"Extracting {zf_path.name}...")
        with zipfile.ZipFile(zf_path, "r") as zf:
            zf.extractall(dfdc_download_dir)

    from deepfake_detector.data.dataset_adapters import adapt_dfdc

    adapt_dfdc(
        dfdc_root=dfdc_download_dir,
        output_raw_dir=RAW_DIR,
        max_videos=max_videos,
    )


def _check_kaggle_available() -> bool:
    """Check that the Kaggle CLI is installed and configured."""
    try:
        result = subprocess.run(
            ["kaggle", "--version"],
            capture_output=True, text=True,
        )
        if result.returncode != 0:
            raise FileNotFoundError
    except FileNotFoundError:
        print("Kaggle CLI not found. Install it with:")
        print("  pip install kaggle")
        print()
        print("Then configure your API credentials:")
        print("  1. Go to https://www.kaggle.com → Account → Create New API Token")
        print("  2. Save kaggle.json to ~/.kaggle/kaggle.json")
        print("  3. chmod 600 ~/.kaggle/kaggle.json")
        return False

    kaggle_json = Path.home() / ".kaggle" / "kaggle.json"
    if not kaggle_json.exists():
        print("Kaggle API credentials not found at ~/.kaggle/kaggle.json")
        print("  1. Go to https://www.kaggle.com → Account → Create New API Token")
        print("  2. Save the downloaded kaggle.json to ~/.kaggle/kaggle.json")
        print("  3. chmod 600 ~/.kaggle/kaggle.json")
        return False

    return True


# ── Helpers ──────────────────────────────────────────────────────────────────


def _create_placeholder_structure():
    """Create the expected directory structure with placeholder instructions."""
    for split in ["real", "fake"]:
        d = RAW_DIR / split
        d.mkdir(parents=True, exist_ok=True)

    readme_path = RAW_DIR / "README.txt"
    readme_path.write_text(
        "Place your dataset here:\n"
        "  raw/real/ — real images or videos\n"
        "  raw/fake/ — fake/manipulated images or videos\n\n"
        "Supported formats: .jpg, .jpeg, .png, .bmp, .webp, .mp4, .avi, .mov, .mkv\n"
        "The preprocessing pipeline will extract faces and split into train/val/test.\n"
    )
    print(f"Created directory structure at {RAW_DIR}")
    print("Place your real/fake data in the appropriate folders, then run preprocessing.")


# ── CLI ──────────────────────────────────────────────────────────────────────


def main():
    parser = argparse.ArgumentParser(
        description="Download deepfake detection datasets",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  python scripts/download_dataset.py --dataset 140k-faces              (StyleGAN fakes)\n"
            "  python scripts/download_dataset.py --dataset diverse-faces            (diffusion + face-swap)\n"
            "  python scripts/download_dataset.py --dataset diverse-faces --max-images 5000\n"
            "  python scripts/download_dataset.py --dataset sample\n"
            "  python scripts/download_dataset.py --dataset ff++ --ff-script ~/ff_download.py\n"
            "  python scripts/download_dataset.py --dataset dfdc --max-videos 300\n"
        ),
    )
    parser.add_argument(
        "--dataset",
        choices=["140k-faces", "diverse-faces", "sample", "ff++", "dfdc"],
        default="140k-faces",
        help="Dataset to download (default: 140k-faces)",
    )
    parser.add_argument(
        "--ff-script",
        type=str,
        default=None,
        help="Path to the official FaceForensics++ download script (received via email)",
    )
    parser.add_argument(
        "--compression",
        choices=FF_COMPRESSIONS,
        default="c23",
        help="FF++ compression level: c0=raw, c23=light (default), c40=heavy",
    )
    parser.add_argument(
        "--methods",
        nargs="+",
        choices=FF_METHODS,
        default=["Deepfakes"],
        help="FF++ manipulation methods to download (default: Deepfakes)",
    )
    parser.add_argument(
        "--max-videos",
        type=int,
        default=None,
        help="Max videos per class (real/fake) for faster prototyping",
    )
    parser.add_argument(
        "--max-images",
        type=int,
        default=None,
        help="Max images per method for diverse-faces (e.g., 5000 for quick training)",
    )
    parser.add_argument(
        "--dff-methods",
        nargs="+",
        choices=DFF_METHODS,
        default=DFF_METHODS,
        help="DFF manipulation methods to download (default: all three)",
    )

    args = parser.parse_args()

    if args.dataset == "140k-faces":
        download_140k_faces()
        return
    elif args.dataset == "diverse-faces":
        download_diverse_faces(
            methods=args.dff_methods,
            max_images=args.max_images,
        )
        return
    elif args.dataset == "sample":
        download_sample_dataset()
    elif args.dataset == "ff++":
        download_faceforensics(
            ff_script=args.ff_script,
            compression=args.compression,
            methods=args.methods,
            max_videos=args.max_videos,
        )
    elif args.dataset == "dfdc":
        download_dfdc(max_videos=args.max_videos)

    print("\nNext step: run face extraction and split into train/val/test")
    print("  python -m deepfake_detector.data.preprocessing")


if __name__ == "__main__":
    main()

"""
Generate modern fake audio samples using open-source TTS systems.

Creates synthetic speech using 2023-2026 era TTS tools to augment training
data and ensure the model can detect modern AI-generated voices.

TTS Systems used:
  - Edge-TTS (Microsoft, free API) — high-quality neural TTS, 400+ voices
  - gTTS (Google) — basic but common TTS
  - Piper TTS (local, fast) — VITS-based, used in Home Assistant

Real speech source:
  - LibriSpeech (clean subset) — for balanced real/fake training pairs

Usage:
  python scripts/generate_modern_fakes.py
  python scripts/generate_modern_fakes.py --num-samples 5000
  python scripts/generate_modern_fakes.py --tts edge-tts --num-samples 2000
  python scripts/generate_modern_fakes.py --tts all --download-real

Requirements:
  pip install edge-tts gTTS
  For Piper: pip install piper-tts (optional, requires model download)
"""

import argparse
import asyncio
import hashlib
import json
import os
import random
import subprocess
import tempfile
import zipfile
from pathlib import Path

import requests
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
AUDIO_RAW_DIR = DATA_DIR / "audio_raw"
GENERATED_DIR = AUDIO_RAW_DIR / "generated_modern"

LIBRISPEECH_URL = "https://www.openslr.org/resources/12/dev-clean.tar.gz"

SAMPLE_TEXTS = [
    "The quick brown fox jumps over the lazy dog near the river bank.",
    "She sells seashells by the seashore every morning before sunrise.",
    "How much wood would a woodchuck chuck if a woodchuck could chuck wood?",
    "Peter Piper picked a peck of pickled peppers from the garden.",
    "The weather today is absolutely beautiful with clear blue skies.",
    "I need to schedule a meeting with the team for next Tuesday afternoon.",
    "Can you please send me the report by the end of the business day?",
    "The artificial intelligence revolution is transforming every industry.",
    "Please confirm your identity by providing your full name and date of birth.",
    "Your account has been compromised and requires immediate verification.",
    "This is an urgent message regarding your recent transaction activity.",
    "Thank you for calling customer support, how may I assist you today?",
    "The stock market experienced significant volatility during trading hours.",
    "Breaking news: a major development has occurred in the ongoing investigation.",
    "Hello everyone, welcome to today's presentation on quarterly results.",
    "I wanted to reach out personally to discuss an exciting opportunity.",
    "The research findings suggest a strong correlation between the variables.",
    "We are pleased to announce the launch of our new product line this quarter.",
    "Security alert: unusual login activity detected on your account.",
    "Good morning, this is your daily briefing on current events and updates.",
    "The committee has decided to move forward with the proposed changes.",
    "I appreciate your patience while we work to resolve this issue promptly.",
    "The new policy will take effect starting from the first of next month.",
    "Could you verify that the information on file is still accurate and current?",
    "We regret to inform you that your application has not been approved.",
    "Congratulations on your recent achievement, the team is very proud.",
    "The flight has been delayed due to severe weather conditions at the airport.",
    "Please leave a message after the tone and I will return your call shortly.",
    "The doctor will see you now, please proceed to examination room three.",
    "Your order has been shipped and should arrive within three to five business days.",
    "I am calling to confirm your appointment scheduled for tomorrow at ten.",
    "The evidence clearly demonstrates that the hypothesis is supported by data.",
    "We look forward to welcoming you to our annual conference next week.",
    "Please be advised that this call may be recorded for quality assurance purposes.",
    "The technology behind large language models continues to advance rapidly.",
    "I would like to transfer you to a specialist who can better assist you.",
    "The deadline for submission has been extended by two additional weeks.",
    "We have detected suspicious activity and recommend changing your password.",
    "The board of directors approved the merger unanimously at the last meeting.",
    "Thank you for your continued support and loyalty as a valued customer.",
]

EDGE_TTS_VOICES = [
    "en-US-GuyNeural",
    "en-US-JennyNeural",
    "en-US-AriaNeural",
    "en-US-DavisNeural",
    "en-US-AmberNeural",
    "en-US-AnaNeural",
    "en-US-AndrewNeural",
    "en-US-EmmaNeural",
    "en-US-BrianNeural",
    "en-US-ChristopherNeural",
    "en-GB-SoniaNeural",
    "en-GB-RyanNeural",
    "en-GB-LibbyNeural",
    "en-AU-NatashaNeural",
    "en-AU-WilliamNeural",
    "en-IN-NeerjaNeural",
    "en-IN-PrabhatNeural",
]


async def generate_edge_tts_sample(text: str, voice: str, output_path: Path) -> bool:
    """Generate a single audio sample using Edge-TTS."""
    try:
        import edge_tts

        communicate = edge_tts.Communicate(text, voice)
        await communicate.save(str(output_path))
        return output_path.exists() and output_path.stat().st_size > 1000
    except Exception:
        return False


async def generate_edge_tts_batch(
    texts: list[str], output_dir: Path, num_samples: int,
) -> int:
    """Generate multiple samples using Edge-TTS with varied voices."""
    output_dir.mkdir(parents=True, exist_ok=True)
    generated = 0

    for i in tqdm(range(num_samples), desc="  Edge-TTS"):
        text = random.choice(texts)
        voice = random.choice(EDGE_TTS_VOICES)
        text_hash = hashlib.md5(f"{text}{voice}{i}".encode()).hexdigest()[:8]
        output_path = output_dir / f"edge_tts_{voice}_{text_hash}.mp3"

        if output_path.exists():
            generated += 1
            continue

        success = await generate_edge_tts_sample(text, voice, output_path)
        if success:
            generated += 1

    return generated


def generate_gtts_batch(
    texts: list[str], output_dir: Path, num_samples: int,
) -> int:
    """Generate samples using Google TTS (gTTS)."""
    try:
        from gtts import gTTS
    except ImportError:
        print("  gTTS not installed. Install with: pip install gTTS")
        return 0

    output_dir.mkdir(parents=True, exist_ok=True)
    generated = 0

    langs = ["en", "en-us", "en-uk", "en-au", "en-in"]

    for i in tqdm(range(num_samples), desc="  gTTS"):
        text = random.choice(texts)
        lang = random.choice(langs)
        text_hash = hashlib.md5(f"{text}{lang}{i}".encode()).hexdigest()[:8]
        output_path = output_dir / f"gtts_{lang}_{text_hash}.mp3"

        if output_path.exists():
            generated += 1
            continue

        try:
            tts = gTTS(text=text, lang=lang.split("-")[0])
            tts.save(str(output_path))
            if output_path.exists() and output_path.stat().st_size > 500:
                generated += 1
        except Exception:
            continue

    return generated


def generate_piper_batch(
    texts: list[str], output_dir: Path, num_samples: int,
) -> int:
    """Generate samples using Piper TTS (VITS-based, local inference)."""
    try:
        result = subprocess.run(
            ["piper", "--help"], capture_output=True, timeout=5,
        )
        piper_available = result.returncode == 0
    except (FileNotFoundError, subprocess.TimeoutExpired):
        piper_available = False

    if not piper_available:
        print("  Piper TTS not installed. Install with: pip install piper-tts")
        print("  Skipping Piper generation.")
        return 0

    output_dir.mkdir(parents=True, exist_ok=True)
    generated = 0

    for i in tqdm(range(num_samples), desc="  Piper TTS"):
        text = random.choice(texts)
        text_hash = hashlib.md5(f"{text}{i}".encode()).hexdigest()[:8]
        output_path = output_dir / f"piper_{text_hash}.wav"

        if output_path.exists():
            generated += 1
            continue

        try:
            proc = subprocess.run(
                ["piper", "--output_file", str(output_path)],
                input=text.encode(),
                capture_output=True, timeout=30,
            )
            if output_path.exists() and output_path.stat().st_size > 500:
                generated += 1
        except (subprocess.TimeoutExpired, Exception):
            continue

    return generated


def download_librispeech_real(max_samples: int = 2000) -> int:
    """
    Download LibriSpeech dev-clean as real speech samples.

    Provides high-quality recorded human speech to balance against
    generated fake samples.
    """
    print("  Downloading LibriSpeech dev-clean (real speech)...")
    real_dir = GENERATED_DIR / "real"
    real_dir.mkdir(parents=True, exist_ok=True)

    existing = list(real_dir.glob("*.flac")) + list(real_dir.glob("*.wav"))
    if len(existing) >= max_samples:
        print(f"  Already have {len(existing)} real samples, skipping.")
        return len(existing)

    tar_path = GENERATED_DIR / "dev-clean.tar.gz"
    if not tar_path.exists():
        try:
            download_file_simple(LIBRISPEECH_URL, tar_path)
        except Exception as e:
            print(f"  Download failed: {e}")
            return 0

    print("  Extracting LibriSpeech...")
    import tarfile
    with tarfile.open(tar_path, "r:gz") as tar:
        tar.extractall(GENERATED_DIR)

    libri_dir = GENERATED_DIR / "LibriSpeech" / "dev-clean"
    if not libri_dir.exists():
        for candidate in GENERATED_DIR.rglob("dev-clean"):
            if candidate.is_dir():
                libri_dir = candidate
                break

    if not libri_dir.exists():
        print("  Could not find extracted LibriSpeech directory.")
        return 0

    flac_files = list(libri_dir.rglob("*.flac"))
    random.shuffle(flac_files)

    copied = 0
    for f in flac_files[:max_samples]:
        dest = real_dir / f.name
        if not dest.exists():
            import shutil
            shutil.copy2(f, dest)
            copied += 1

    print(f"  Copied {copied} real speech files.")
    return copied


def download_file_simple(url: str, dest: Path):
    """Download a file with progress bar."""
    resp = requests.get(url, stream=True, timeout=120)
    resp.raise_for_status()
    total = int(resp.headers.get("content-length", 0))

    with open(dest, "wb") as f, tqdm(
        total=total, unit="B", unit_scale=True, desc=dest.name,
    ) as bar:
        for chunk in resp.iter_content(chunk_size=8192):
            f.write(chunk)
            bar.update(len(chunk))


def main():
    parser = argparse.ArgumentParser(
        description="Generate modern fake audio samples for training",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "This script generates synthetic speech using modern TTS systems\n"
            "to augment training data for detecting 2023-2026 era AI voices.\n\n"
            "Examples:\n"
            "  python scripts/generate_modern_fakes.py --num-samples 2000\n"
            "  python scripts/generate_modern_fakes.py --tts edge-tts --num-samples 5000\n"
            "  python scripts/generate_modern_fakes.py --tts all --download-real\n"
        ),
    )
    parser.add_argument(
        "--tts", nargs="+",
        choices=["edge-tts", "gtts", "piper", "all"],
        default=["all"],
        help="TTS systems to use for generation (default: all)",
    )
    parser.add_argument(
        "--num-samples", type=int, default=2000,
        help="Number of samples to generate per TTS system (default: 2000)",
    )
    parser.add_argument(
        "--download-real", action="store_true",
        help="Download LibriSpeech dev-clean as real speech samples",
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help="Random seed for reproducibility",
    )

    args = parser.parse_args()
    random.seed(args.seed)

    tts_systems = args.tts
    if "all" in tts_systems:
        tts_systems = ["edge-tts", "gtts", "piper"]

    print("=" * 60)
    print("Generating Modern Fake Audio Samples")
    print("=" * 60)
    print(f"  TTS systems: {', '.join(tts_systems)}")
    print(f"  Samples per system: {args.num_samples}")
    print(f"  Output: {GENERATED_DIR}")
    print()

    total_generated = 0

    if "edge-tts" in tts_systems:
        print("\n[Edge-TTS] Microsoft Neural TTS (400+ voices)")
        try:
            import edge_tts
            edge_dir = GENERATED_DIR / "fake" / "edge_tts"
            count = asyncio.run(
                generate_edge_tts_batch(SAMPLE_TEXTS, edge_dir, args.num_samples)
            )
            print(f"  Generated: {count} samples")
            total_generated += count
        except ImportError:
            print("  edge-tts not installed. Install with: pip install edge-tts")

    if "gtts" in tts_systems:
        print("\n[gTTS] Google Text-to-Speech")
        gtts_dir = GENERATED_DIR / "fake" / "gtts"
        count = generate_gtts_batch(SAMPLE_TEXTS, gtts_dir, args.num_samples)
        print(f"  Generated: {count} samples")
        total_generated += count

    if "piper" in tts_systems:
        print("\n[Piper] VITS-based local TTS")
        piper_dir = GENERATED_DIR / "fake" / "piper"
        count = generate_piper_batch(SAMPLE_TEXTS, piper_dir, args.num_samples)
        print(f"  Generated: {count} samples")
        total_generated += count

    if args.download_real:
        print("\n[LibriSpeech] Downloading real speech samples...")
        real_count = download_librispeech_real(max_samples=args.num_samples)
        print(f"  Real samples: {real_count}")

    print(f"\n{'='*60}")
    print(f"Total fake samples generated: {total_generated}")
    print(f"Output directory: {GENERATED_DIR}")
    print()
    print("Next steps:")
    print("  1. Run audio preprocessing:")
    print("     python -m deepfake_detector.data.audio_preprocessing")
    print("  2. Train audio model:")
    print("     python -m deepfake_detector.training.train_audio")
    print("=" * 60)


if __name__ == "__main__":
    main()

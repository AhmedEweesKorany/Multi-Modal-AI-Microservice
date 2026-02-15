"""
Test STT endpoint with multiple audio formats (MP3, OGG, WAV, FLAC).
Run the server first: python main.py  (or PORT=8001 python main.py)
Then: python test_stt_formats.py [path_to_audio.mp3]
"""
import os
import sys
from pathlib import Path

import requests
from pydub import AudioSegment
from pydub.generators import Sine

PORT = os.getenv("PORT", "8000")
BASE_URL = f"http://127.0.0.1:{PORT}"


def create_test_audio(output_dir: Path) -> dict[str, Path]:
    """Create short test files in multiple formats. Returns {format: path}."""
    output_dir.mkdir(exist_ok=True)
    # Generate 2 seconds of 440Hz tone (pydub can't do speech, but tests format handling)
    tone = Sine(440).to_audio_segment(duration=2000)
    paths = {}
    for fmt, ext in [("mp3", "mp3"), ("ogg", "ogg"), ("wav", "wav"), ("flac", "flac")]:
        p = output_dir / f"test_audio.{ext}"
        tone.export(p, format=fmt)
        paths[fmt] = p
    return paths


def convert_source_to_formats(source_path: Path, output_dir: Path) -> dict[str, Path]:
    """Convert source audio to MP3, OGG, WAV, FLAC."""
    output_dir.mkdir(exist_ok=True)
    ext = source_path.suffix.lstrip(".").lower()
    seg = AudioSegment.from_file(source_path, format=ext or "mp3")
    paths = {}
    for fmt, out_ext in [("mp3", "mp3"), ("ogg", "ogg"), ("wav", "wav"), ("flac", "flac")]:
        p = output_dir / f"converted.{out_ext}"
        seg.export(p, format=fmt)
        paths[fmt] = p
    return paths


def test_stt(file_path: Path, language: str = "en") -> tuple[bool, str]:
    """POST audio to /stt, return (success, message)."""
    try:
        mime = {"mp3": "audio/mpeg", "ogg": "audio/ogg", "wav": "audio/wav", "flac": "audio/flac"}.get(
            file_path.suffix.lstrip(".").lower(), "audio/mpeg"
        )
        with open(file_path, "rb") as f:
            r = requests.post(
                f"{BASE_URL}/stt",
                files={"file": (file_path.name, f, mime)},
                data={"language": language} if language else {},
                timeout=60,
            )
        if r.status_code == 200:
            text = r.json().get("text", "")
            return True, f"OK: {text[:80]}..." if len(text) > 80 else f"OK: {text or '(empty)'}"
        return False, f"HTTP {r.status_code}: {r.text[:200]}"
    except requests.exceptions.ConnectionError:
        return False, "Connection failed — is the server running? (python main.py)"
    except Exception as e:
        return False, str(e)


def main():
    test_dir = Path("temp_audio")
    if len(sys.argv) > 1:
        source = Path(sys.argv[1])
        if not source.exists():
            print(f"File not found: {source}")
            sys.exit(1)
        print(f"Converting {source} to MP3, OGG, WAV, FLAC...")
        files = convert_source_to_formats(source, test_dir)
    else:
        print("No source file given. Creating synthetic test audio (tone)...")
        files = create_test_audio(test_dir)

    print("\nTesting /stt endpoint with each format:\n")
    all_ok = True
    for fmt, path in files.items():
        ok, msg = test_stt(path)
        status = "[OK]" if ok else "[FAIL]"
        print(f"  {status} {fmt.upper():6} {path.name}: {msg}")
        if not ok:
            all_ok = False

    print("\n" + ("All format tests passed." if all_ok else "Some tests failed."))
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()

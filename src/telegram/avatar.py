"""Local French speech transcription and talking-avatar video generation."""
from __future__ import annotations

import array
import functools
import math
import os
import re
import subprocess
import sys
import tempfile
import unicodedata
import wave
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
AVATAR_DIR = ROOT / "assets" / "avatar"
CLOSED_MOUTH = AVATAR_DIR / "mechanic-mouth-closed.png"
OPEN_MOUTH = AVATAR_DIR / "mechanic-mouth-open.png"
PIPER_MODEL = Path(os.getenv(
    "PIPER_MODEL",
    str(ROOT / "models" / "piper" / "fr_FR-siwis-medium.onnx"),
))
FFMPEG_EXECUTABLE = os.getenv("FFMPEG_EXECUTABLE", "ffmpeg")
VIDEO_FPS = 12


@functools.lru_cache(maxsize=1)
def _whisper_model():
    from faster_whisper import WhisperModel

    return WhisperModel("small", device="cpu", compute_type="int8")


def transcribe_voice(audio_path: str | Path) -> str:
    """Transcribe local audio in French using the CPU int8 Whisper model."""
    segments, _ = _whisper_model().transcribe(
        str(audio_path), language="fr", task="transcribe", beam_size=5)
    transcript = " ".join(segment.text.strip() for segment in segments).strip()
    if not transcript:
        raise ValueError("Aucune parole n’a pu être reconnue.")
    return transcript


def speech_text(data: dict, safety_warnings: list[str] | None = None) -> str:
    """Make a short, plain readout with safety alerts before the answer."""
    parts = list(safety_warnings or [])
    answer = str(data.get("answer") or "").strip()
    if answer:
        parts.append(answer)

    text = " ".join(parts)
    text = re.sub(r"<[^>]*>", " ", text)
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    text = re.sub(r"https?://\S+", " ", text)
    text = re.sub(r"[*_`~#]+", " ", text)
    text = "".join(
        char for char in text
        if unicodedata.category(char) not in {"So", "Sk"}
        and char not in {"\u200d", "\ufe0e", "\ufe0f"}
    )
    text = re.sub(r"\s+", " ", text).strip()
    return text[:600].rstrip()


def _frame_runs(audio_path: Path) -> list[tuple[str, float]]:
    with wave.open(str(audio_path), "rb") as audio:
        sample_rate = audio.getframerate()
        channels = audio.getnchannels()
        sample_width = audio.getsampwidth()
        raw = audio.readframes(audio.getnframes())
    if sample_width != 2 or not sample_rate or not channels:
        raise ValueError("Piper doit produire un WAV PCM 16 bits valide.")

    samples = array.array("h")
    samples.frombytes(raw[:len(raw) - len(raw) % 2])
    if sys.byteorder != "little":
        samples.byteswap()
    if channels > 1:
        samples = samples[::channels]
    samples_per_frame = max(1, round(sample_rate / VIDEO_FPS))
    levels: list[tuple[float, float]] = []
    for offset in range(0, len(samples), samples_per_frame):
        frame = samples[offset:offset + samples_per_frame]
        if not frame:
            continue
        rms = math.sqrt(sum(sample * sample for sample in frame) / len(frame))
        levels.append((rms, len(frame) / sample_rate))
    if not levels:
        raise ValueError("Le fichier vocal généré est vide.")

    threshold = max(180.0, max(level for level, _ in levels) * 0.2)
    runs: list[tuple[str, float]] = []
    for level, duration in levels:
        image = "open" if level >= threshold else "closed"
        if runs and runs[-1][0] == image:
            previous_image, previous_duration = runs[-1]
            runs[-1] = (previous_image, previous_duration + duration)
        else:
            runs.append((image, duration))
    return runs


def _concat_path(path: Path) -> str:
    return str(path.resolve()).replace("\\", "/").replace("'", "'\\''")


def _write_frame_manifest(manifest: Path, audio_path: Path) -> None:
    images = {"open": OPEN_MOUTH, "closed": CLOSED_MOUTH}
    runs = _frame_runs(audio_path)
    if not all(path.is_file() for path in images.values()):
        raise FileNotFoundError(f"Images d’avatar manquantes dans {AVATAR_DIR}.")
    lines = []
    for image, duration in runs:
        lines.extend((
            f"file '{_concat_path(images[image])}'",
            f"duration {duration:.6f}",
        ))
    lines.append(f"file '{_concat_path(images[runs[-1][0]])}'")
    manifest.write_text("\n".join(lines) + "\n", encoding="utf-8")


def create_avatar_video(text: str) -> Path:
    """Synthesize French speech and return a temporary MP4 avatar video."""
    readout = str(text or "").strip()
    if not readout:
        raise ValueError("Le texte à lire est vide.")
    if len(readout) > 600:
        raise ValueError("Le texte à lire dépasse 600 caractères.")
    model_path = Path(os.getenv("PIPER_MODEL", str(PIPER_MODEL)))
    if not model_path.is_file():
        raise FileNotFoundError(f"Modèle Piper introuvable : {model_path}")
    model_config = model_path.with_suffix(".onnx.json")
    if not model_config.is_file():
        raise FileNotFoundError(f"Configuration Piper introuvable : {model_config}")

    output = tempfile.NamedTemporaryFile(
        prefix="maintidoc-avatar-", suffix=".mp4", delete=False)
    output_path = Path(output.name)
    output.close()
    try:
        with tempfile.TemporaryDirectory(prefix="maintidoc-avatar-") as workdir:
            work = Path(workdir)
            audio_path = work / "speech.wav"
            manifest = work / "frames.txt"
            subprocess.run(
                [sys.executable, "-m", "piper_tts", "-m", str(model_path),
                 "-f", str(audio_path), "--", readout],
                capture_output=True, check=True, timeout=180,
            )
            _write_frame_manifest(manifest, audio_path)
            subprocess.run(
                [FFMPEG_EXECUTABLE, "-y", "-f", "concat", "-safe", "0",
                 "-i", str(manifest), "-i", str(audio_path),
                 "-map", "0:v:0", "-map", "1:a:0", "-r", str(VIDEO_FPS),
                 "-c:v", "libx264", "-preset", "ultrafast",
                 "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest",
                 "-movflags", "+faststart", str(output_path)],
                capture_output=True, check=True, timeout=240,
            )
        return output_path
    except Exception:
        output_path.unlink(missing_ok=True)
        raise

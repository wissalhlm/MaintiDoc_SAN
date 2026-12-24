from __future__ import annotations

import array
import sys
import types
import wave
from pathlib import Path

import pytest

from src.telegram import avatar


def test_transcription_uses_small_cpu_int8_and_french(monkeypatch, tmp_path):
    seen = {}

    class FakeWhisperModel:
        def __init__(self, model, device, compute_type):
            seen.update(model=model, device=device, compute_type=compute_type)

        def transcribe(self, audio_path, **kwargs):
            seen.update(path=audio_path, **kwargs)
            return iter([types.SimpleNamespace(text=" Bonjour "),
                         types.SimpleNamespace(text="MaintiDoc.")]), None

    monkeypatch.setitem(
        sys.modules, "faster_whisper",
        types.SimpleNamespace(WhisperModel=FakeWhisperModel))
    avatar._whisper_model.cache_clear()
    try:
        audio = tmp_path / "voice.ogg"
        audio.write_bytes(b"audio")
        transcript = avatar.transcribe_voice(audio)
    finally:
        avatar._whisper_model.cache_clear()

    assert transcript == "Bonjour MaintiDoc."
    assert seen["model"] == "small"
    assert seen["device"] == "cpu"
    assert seen["compute_type"] == "int8"
    assert seen["language"] == "fr"
    assert seen["task"] == "transcribe"


def test_speech_text_prioritizes_safety_and_excludes_sources_emojis():
    spoken = avatar.speech_text(
        {
            "answer": "<b>Inspectez le véhicule.</b> 🔧",
            "citations": [{"document_title": "Manuel atelier, page 8"}],
        },
        ["Alerte de sécurité en premier."],
    )

    assert spoken.startswith("Alerte de sécurité en premier.")
    assert "Inspectez le véhicule." in spoken
    assert "Manuel atelier" not in spoken
    assert "🔧" not in spoken

    assert len(avatar.speech_text({"answer": "x" * 800})) <= 600


def test_video_generation_uses_piper_and_ffmpeg_and_cleans_workfiles(
        monkeypatch, tmp_path):
    model = tmp_path / "fr_FR-siwis-medium.onnx"
    model.write_bytes(b"model")
    model.with_suffix(".onnx.json").write_text("{}", encoding="utf-8")
    monkeypatch.delenv("PIPER_MODEL", raising=False)
    monkeypatch.setattr(avatar, "PIPER_MODEL", model)
    monkeypatch.setattr(avatar, "FFMPEG_EXECUTABLE", "ffmpeg-test")
    calls = []

    def fake_run(command, **kwargs):
        calls.append(command)
        if command[1:3] == ["-m", "piper_tts"]:
            with wave.open(command[command.index("-f") + 1], "wb") as wav:
                wav.setnchannels(1)
                wav.setsampwidth(2)
                wav.setframerate(1200)
                wav.writeframes(array.array("h", [0] * 600 + [12000] * 600).tobytes())
        else:
            manifest = Path(command[command.index("-i") + 1]).read_text(
                encoding="utf-8")
            assert "mechanic-mouth-closed.png" in manifest
            assert "mechanic-mouth-open.png" in manifest
            Path(command[-1]).write_bytes(b"mp4")

    monkeypatch.setattr(avatar.subprocess, "run", fake_run)
    video_path = avatar.create_avatar_video("Contrôlez le véhicule.")
    try:
        assert video_path.read_bytes() == b"mp4"
        assert calls[0][1:3] == ["-m", "piper_tts"]
        assert calls[1][0] == "ffmpeg-test"
        assert calls[0][calls[0].index("-m", 3) + 1] == str(model)
        assert calls[0][-1] == "Contrôlez le véhicule."
    finally:
        video_path.unlink(missing_ok=True)


def test_video_generation_rejects_text_over_limit():
    with pytest.raises(ValueError, match="600"):
        avatar.create_avatar_video("x" * 601)

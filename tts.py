"""
tts.py - Piper TTS synthesis via the piper.exe executable.

Synthesizes speech from text using a Piper .onnx voice model, streaming raw
PCM audio to the caller. Uses the piper.exe executable bundled in the venv.

Read-only: never writes audio files to the read-only podderfy directory.
"""

import os
import sys
import subprocess
import numpy as np
import sounddevice as sd


def get_app_dir():
    """Return the real folder containing Brigid.exe (or tts.py when not frozen)."""
    if getattr(sys, "frozen", False):
        return os.path.dirname(os.path.abspath(sys.executable))
    return os.path.dirname(os.path.abspath(__file__))


def find_piper_exe():
    """Locate piper.exe in the local venv next to the app."""
    app_dir = get_app_dir()
    for venv_name in ("venv", ".venv"):
        candidate = os.path.join(app_dir, venv_name, "Scripts", "piper.exe")
        if os.path.isfile(candidate):
            return candidate
    return os.path.join(app_dir, "venv", "Scripts", "piper.exe")


class TTS:
    def __init__(self, voice_model, output_device=5, sample_rate=16000):
        """
        Args:
            voice_model: path to the .onnx voice model.
            output_device: index of the output device for playback.
            sample_rate: expected sample rate (default 16000 for Piper).
        """
        self.voice_model = voice_model
        self.output_device = output_device
        self.sample_rate = sample_rate

    def synthesize(self, text):
        """
        Synthesize text to raw PCM audio.

        Args:
            text: text to synthesize.

        Returns:
            numpy array of int16 PCM audio (mono), or None on failure.
        """
        piper_exe = find_piper_exe()

        cmd = [
            piper_exe,
            "-m", self.voice_model,
            "--output-raw",
            "--sentence-silence", "0.1",
        ]
        try:
            result = subprocess.run(
                cmd,
                input=text.encode("utf-8"),
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=60,
            )
            if result.returncode != 0:
                print(f"  [tts] piper error: {result.stderr.decode('utf-8', errors='replace')}")
                return None
            audio = np.frombuffer(result.stdout, dtype=np.int16)
            return audio.reshape(-1, 1)
        except Exception as e:
            print(f"  [tts] Synthesis failed: {e}")
            return None

    def synthesize_with_timing(self, text):
        """
        Synthesize text to raw PCM audio and return its duration in seconds.

        Args:
            text: text to synthesize.

        Returns:
            tuple (numpy array of int16 PCM audio, duration_seconds), or None on failure.
        """
        piper_exe = find_piper_exe()

        cmd = [
            piper_exe,
            "-m", self.voice_model,
            "--output-raw",
            "--sentence-silence", "0.1",
        ]
        try:
            result = subprocess.run(
                cmd,
                input=text.encode("utf-8"),
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=60,
            )
            if result.returncode != 0:
                print(f"  [tts] piper error: {result.stderr.decode('utf-8', errors='replace')}")
                return None
            audio = np.frombuffer(result.stdout, dtype=np.int16)
            duration = audio.size / float(self.sample_rate)
            return audio.reshape(-1, 1), duration
        except Exception as e:
            print(f"  [tts] Synthesis failed: {e}")
            return None

    def play(self, audio):
        """
        Play synthesized audio through the output device.

        Args:
            audio: numpy array of int16 PCM audio (mono).
        """
        if audio is None:
            return
        try:
            sd.play(audio, samplerate=self.sample_rate, device=self.output_device)
            sd.wait()
        except Exception as e:
            print(f"  [tts] Play failed: {e}")
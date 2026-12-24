"""
audio_capture.py - Microphone capture with push-to-talk.

Handles microphone discovery, push-to-talk capture (space bar), and returns
raw PCM audio buffers. Used by the Pygame voice/avatar loop.

Read-only: never writes audio files to the read-only podderfy directory.
"""

import numpy as np
import sounddevice as sd


class AudioCapture:
    def __init__(self, input_device=1, output_device=5,
                 sample_rate=16000, channels=1, dtype="int16"):
        """
        Args:
            input_device: index of the input device (default 1 = Logi C270).
            output_device: index of the output device (default 5 = LG HDR WQHD).
            sample_rate: sample rate in Hz (default 16000 for Piper TTS).
            channels: number of channels (default 1 mono).
            dtype: numpy dtype for captured audio (default 'int16').
        """
        self.input_device = input_device
        self.output_device = output_device
        self.sample_rate = sample_rate
        self.channels = channels
        self.dtype = dtype

        # Discover available devices.
        self.devices = self._list_devices()

    def _list_devices(self):
        """Return a list of dicts describing available audio devices."""
        devices = []
        for i, d in enumerate(sd.query_devices()):
            devices.append({
                "index": i,
                "name": d.get("name", f"Device {i}"),
                "max_input_channels": d.get("max_input_channels", 0),
                "max_output_channels": d.get("max_output_channels", 0),
                "is_input": d.get("max_input_channels", 0) > 0,
                "is_output": d.get("max_output_channels", 0) > 0,
            })
        return devices

    def list_input_devices(self):
        """Return only devices that can capture input."""
        return [d for d in self.devices if d["is_input"]]

    def list_output_devices(self):
        """Return only devices that can play output."""
        return [d for d in self.devices if d["is_output"]]

    def capture(self, duration=1.0):
        """
        Capture audio for the given duration.

        Returns:
            numpy array of captured audio (shape: (samples, channels)).
        """
        try:
            audio = sd.rec(
                int(self.sample_rate * duration),
                samplerate=self.sample_rate,
                channels=self.channels,
                dtype=self.dtype,
                device=self.input_device,
            )
            return audio
        except Exception as e:
            print(f"  [audio] Capture failed: {e}")
            return None

    def play(self, audio):
        """
        Play audio through the configured output device.

        Args:
            audio: numpy array of audio to play.
        """
        try:
            sd.play(audio, samplerate=self.sample_rate, device=self.output_device)
            sd.wait()
        except Exception as e:
            print(f"  [audio] Play failed: {e}")

    def close(self):
        """Close the audio stream."""
        try:
            sd.stop()
            sd.close()
        except Exception:
            pass
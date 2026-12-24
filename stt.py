"""
stt.py - Local speech-to-text using faster-whisper.

Transcribes captured audio to text locally without sending audio to any
external service. Used for push-to-talk voice input.

Read-only: never writes audio files to the read-only podderfy directory.
"""

import numpy as np
import faster_whisper


class STT:
    def __init__(self, model_size="base", device="cpu"):
        """
        Args:
            model_size: faster-whisper model size ('tiny', 'base', 'small',
                'medium', 'large'). Default 'base' for speed.
            device: 'cpu' or 'cuda'. Default 'cpu'.
        """
        self.device = device
        self.model = None
        self._load_model(model_size)

    def _load_model(self, model_size):
        """Load the faster-whisper model."""
        try:
            self.model = faster_whisper.WhisperModel(
                model_size_or_path=model_size,
                device=self.device,
                compute_type="int8",
            )
        except Exception as e:
            print(f"  [stt] Failed to load model: {e}")
            self.model = None

    def transcribe(self, audio):
        """
        Transcribe audio to text.

        Args:
            audio: 1D numpy array (float32 in [-1.0, 1.0] or int16 mono).

        Returns:
            str of transcribed text.
        """
        if self.model is None or audio is None:
            return ""

        arr = np.asarray(audio).flatten()
        if arr.size == 0:
            return ""

        if arr.dtype == np.int16:
            arr = arr.astype(np.float32) / 32768.0
        elif arr.dtype != np.float32:
            arr = arr.astype(np.float32)

        # If unnormalized int16-range floats are passed, scale back to [-1.0, 1.0].
        max_abs = float(np.max(np.abs(arr)))
        if max_abs > 1.5:
            arr = arr / 32768.0

        arr = np.clip(arr, -1.0, 1.0)

        segments, info = self.model.transcribe(
            arr,
            language="en",
            vad_filter=True,
        )

        text = " ".join(seg.text.strip() for seg in segments)
        return text.strip()

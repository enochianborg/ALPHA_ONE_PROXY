"""
animation.py - Pose frame animation controller.

Controls which pose frame is displayed based on the current state
(idle, listening, thinking, speaking) and live audio RMS amplitude/cadence.

Read-only: never writes image files to the read-only podderfy directory.
"""

import re

import numpy as np


class AnimationController:
    # Fallback pose names (used only if a persona folder lacks matching files).
    FRAME_POSES = {
        "idle": ["01_idle_neutral", "02_idle_soft_smile", "03_idle_blink_down"],
        "listening": ["07_listening_head_tilt_left", "08_listening_focused", "09_listening_surprised_curious"],
        "thinking": ["13_thinking_glance_left", "14_thinking_glance_right", "15_thinking_skeptical_brow"],
        "speaking": ["19_speaking_neutral_pause", "20_speaking_open_mid", "21_speaking_round_o"],
    }

    def __init__(self, frame_size=(256, 256)):
        self.frame_size = frame_size
        self.current_state = "idle"
        self.current_frame_index = 0
        self.current_frame = None
        self._poses = []
        # Index within the current state's pose list (drives frame cycling).
        self._state_index = 0
        # Dynamically built map: state -> list of pose stems actually loaded.
        self.pose_map = {}

    @staticmethod
    def _parse_state(stem):
        """Extract the state (idle/listening/thinking/speaking) from a pose stem.

        e.g. '01_idle_neutral' -> 'idle', '14_listening_focused' -> 'listening'.
        """
        parts = stem.split("_")
        if len(parts) >= 2 and parts[1] in ("idle", "listening", "thinking", "speaking"):
            return parts[1]
        return None

    def load_persona(self, folder):
        """
        Load all .jpg pose frames from a persona folder.

        Args:
            folder: path to the persona folder.

        Returns:
            list of PIL Image objects, or None if folder is empty.
        """
        import os
        from PIL import Image

        self._poses = []
        self.pose_map = {}
        if not os.path.isdir(folder):
            return None

        files = sorted([f for f in os.listdir(folder) if f.lower().endswith((".jpg", ".jpeg"))])
        if not files:
            return None

        for f in files:
            try:
                img = Image.open(os.path.join(folder, f)).convert("RGB")
                img = img.resize(self.frame_size, Image.LANCZOS)
                stem = os.path.splitext(f)[0]
                self._poses.append((img, stem))
                state = self._parse_state(stem)
                if state:
                    self.pose_map.setdefault(state, []).append(stem)
            except Exception:
                continue

        return self._poses

    def get_frame(self, state="idle"):
        """
        Get the current frame for the given state, advancing through the
        state's frames each call (circular).

        Args:
            state: one of 'idle', 'listening', 'thinking', 'speaking'.

        Returns:
            PIL Image object, or the current frame if unavailable.
        """
        state = state.lower()
        # Prefer the dynamically-built map from the loaded persona; fall back
        # to the hardcoded FRAME_POSES only if the persona lacks matching files.
        poses = self.pose_map.get(state) or self.FRAME_POSES.get(state)
        if not poses:
            poses = ["01_idle_neutral"]

        # Advance the state index (circular) to the next frame in this state.
        self._advance_state_index(poses)

        # Find the matching pose image for the current index in this state.
        for pose, stem in self._poses:
            if stem == poses[self._state_index]:
                self.current_state = state
                self.current_frame = pose
                self.current_frame_index = poses.index(stem)
                return pose

        # Fallback: use idle frames if any loaded.
        if self._poses:
            self.current_frame = self._poses[0][0]
            self.current_state = "idle"
            return self._poses[0][0]

        return None

    def _advance_state_index(self, poses):
        """Advance the state index within the given pose list (circular)."""
        if not poses:
            return
        self._state_index = (self._state_index + 1) % len(poses)
        self.current_frame_index = self._state_index
        # Update current_frame to the next pose if it exists.
        for pose, stem in self._poses:
            if stem == poses[self._state_index]:
                self.current_frame = pose
                self.current_frame_index = poses.index(stem)
                return

    def advance(self):
        """Advance to the next frame in the current state (circular)."""
        if not self._poses:
            return
        self.current_frame_index = (self.current_frame_index + 1) % len(self._poses)
        self.current_frame = self._poses[self.current_frame_index][0]

    def compute_rms(self, audio):
        """
        Compute RMS amplitude of audio.

        Args:
            audio: numpy array of int16 audio (mono).

        Returns:
            float RMS value.
        """
        if audio is None or audio.size == 0:
            return 0.0
        audio = audio.astype(np.float32)
        return float(np.sqrt(np.mean(audio ** 2)))
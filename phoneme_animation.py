"""
phoneme_animation.py - Phoneme-aligned avatar animation synced to audio.

Builds a frame timeline (list of (time_offset_seconds, pose_stem)) that matches
the length of the synthesized audio, then plays the audio while advancing the
avatar through speaking frames in real time so the displayed frame aligns with
the spoken words/phonemes (e.g. the "O" sound shows the round-mouth frame).

Read-only: never writes image files to the read-only podderfy directory.
"""

import re
import numpy as np


# Map each phoneme/word to a speaking pose stem.
# Grouped by mouth shape / sound so the avatar matches the phonetics.
PHONEME_TO_POSE = {
    # Vowels
    "a": "38_speaking_open_wide",
    "aa": "38_speaking_open_wide",
    "e": "36_speaking_soft_low",
    "ee": "36_speaking_soft_low",
    "i": "37_speaking_open_mid",
    "ih": "37_speaking_open_mid",
    "iy": "37_speaking_open_mid",
    "o": "39_speaking_round_o",
    "ow": "39_speaking_round_o",
    "oo": "39_speaking_round_o",
    "uh": "35_speaking_subtle_consonant",
    "uw": "35_speaking_subtle_consonant",
    "ax": "35_speaking_subtle_consonant",
    # Consonants - open mouth for plosives/fricatives
    "b": "40_speaking_emphasis",
    "d": "40_speaking_emphasis",
    "g": "40_speaking_emphasis",
    "f": "42_speaking_bright_smile",
    "k": "40_speaking_emphasis",
    "p": "40_speaking_emphasis",
    "t": "40_speaking_emphasis",
    "v": "41_speaking_warm",
    "z": "41_speaking_warm",
    "s": "41_speaking_warm",
    "sh": "41_speaking_warm",
    "ch": "41_speaking_warm",
    "zh": "41_speaking_warm",
    "h": "43_speaking_warm_closing",
    "w": "43_speaking_warm_closing",
    "m": "44_speaking_serious_intense",
    "n": "44_speaking_serious_intense",
    "ng": "44_speaking_serious_intense",
    "r": "45_speaking_suspicious_lean",
    "er": "45_speaking_suspicious_lean",
    "l": "45_speaking_suspicious_lean",
    "y": "45_speaking_suspicious_lean",
    "th": "45_speaking_suspicious_lean",
    # Punctuation / pauses
    ",": "33_speaking_neutral_pause",
    ".": "33_speaking_neutral_pause",
    "!": "33_speaking_neutral_pause",
    "?": "33_speaking_neutral_pause",
    "...": "33_speaking_neutral_pause",
    "  ": "33_speaking_neutral_pause",
    "": "33_speaking_neutral_pause",
}


def _pose_for_text(text):
    """Return the best speaking pose stem for a word/phoneme string."""
    text = text.strip().lower()
    if not text:
        return "33_speaking_neutral_pause"
    if text in PHONEME_TO_POSE:
        return PHONEME_TO_POSE[text]
    # First character drives the mouth shape.
    first = text[0]
    return PHONEME_TO_POSE.get(first, "40_speaking_emphasis")


def build_speaking_timeline(text, duration_seconds, fps=30):
    """
    Build a phoneme-aligned frame timeline for the given text.

    The timeline is a list of (time_offset_seconds, pose_stem) entries that
    span the full audio duration. Each phoneme/word gets a short time slice so
    the avatar's mouth matches the sound being spoken.

    Args:
        text: the text being spoken.
        duration_seconds: total length of the audio in seconds.
        fps: frames per second used to compute per-phoneme durations.

    Returns:
        list of (time_offset_seconds, pose_stem) tuples.
    """
    if duration_seconds <= 0:
        return [(0.0, "33_speaking_neutral_pause")]

    # Split into tokens: phonemes and words.
    tokens = re.findall(r"[a-zA-Z]+|[.,!?…]+|\s+", text)

    # Assign a time slice to each token.
    token_times = []
    for tok in tokens:
        if re.match(r"^[a-zA-Z]+$", tok):
            # A word: give each letter a slice, but cap the word's total time.
            letters = list(tok)
            word_max = max(0.05, min(0.15, duration_seconds / (len(tokens) + 1)))
            per_letter = word_max / len(letters)
            for _ in letters:
                token_times.append(per_letter)
        else:
            # Punctuation / space: short pause.
            token_times.append(0.08)

    # Normalize token_times to sum to duration_seconds.
    total = sum(token_times)
    if total <= 0:
        token_times = [duration_seconds / max(1, len(token_times))] * len(token_times)
    else:
        token_times = [t * (duration_seconds / total) for t in token_times]

    # Build the timeline.
    timeline = []
    t = 0.0
    for i, tok in enumerate(tokens):
        pose = _pose_for_text(tok)
        timeline.append((round(t, 3), pose))
        t += token_times[i]

    # Pad the timeline to cover the full duration.
    while t < duration_seconds:
        pose = "33_speaking_neutral_pause"
        timeline.append((round(t, 3), pose))
        t += 0.05

    return timeline


class PhonemeAnimator:
    """
    Plays audio while advancing the avatar through a phoneme-aligned timeline.

    The timeline is pre-computed to match the audio length, then playback starts
    and the avatar advances through frames in sync with the audio.
    """

    def __init__(self, persona_folder, fps=30):
        """
        Args:
            persona_folder: path to the persona folder (e.g. personas/GIRL__master_48).
            fps: frames per second for timeline computation.
        """
        from animation import AnimationController
        self.animation = AnimationController()
        self.animation.load_persona(persona_folder)
        self.fps = fps
        self._timeline = []
        self._current_time = 0.0
        self._playing = False
        # Callback that sets the avatar's displayed image (set by the app).
        self._set_display = None

    def set_display_callback(self, callback):
        """Set the callback used to update the avatar's displayed image."""
        self._set_display = callback

    def prepare(self, text, duration_seconds):
        """Pre-compute the phoneme-aligned timeline for the given text."""
        self._timeline = build_speaking_timeline(text, duration_seconds, self.fps)
        self._current_time = 0.0
        self._playing = False
        return self._timeline

    def start(self, audio):
        """Start playback of audio with the phoneme timeline."""
        if audio is None or audio.size == 0:
            return
        import sounddevice as sd
        sd.play(audio, samplerate=16000, device=5)
        self._playing = True
        self._current_time = 0.0
        # Show the first frame immediately.
        self._show_frame(self._timeline[0] if self._timeline else (0.0, "33_speaking_neutral_pause"))

    def update(self, dt):
        """
        Advance the avatar through the timeline in sync with the audio.

        Args:
            dt: seconds elapsed since the last update.
        """
        if not self._playing:
            return
        if self._current_time >= len(self._timeline):
            self._playing = False
            return

        # Advance time and find the next frame.
        self._current_time += dt
        while (
            self._current_time >= self._timeline[0][0]
            and self._current_time < len(self._timeline)
        ):
            self._current_time -= self._timeline.pop(0)[0]

        if self._timeline:
            time_offset, pose = self._timeline[0]
            self._show_frame((time_offset, pose))

    def _show_frame(self, entry):
        """Display the speaking frame for the given (time_offset, pose) entry."""
        if not self._timeline:
            return
        time_offset, pose = self._timeline[0]
        # Find the matching pose image in the loaded poses.
        for pose_img, stem in self.animation._poses:
            if stem == pose:
                if self._set_display:
                    self._set_display(pose_img)
                return
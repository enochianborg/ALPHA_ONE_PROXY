"""
voice_discovery.py - Read-only Piper voice model discovery.

Scans the read-only podderfy voices directory for matched Piper .onnx and
.onnx.json voice models and inspects their metadata (sample rate, speaker)
without modifying anything.

Read-only: never writes, creates, edits, or deletes anything inside the
podderfy voices directory.
"""

import os
import json


VOICES_DIR = "C:\\Users\\enoch\\Desktop\\podderfy\\assets\\voices"


def discover_voices(voices_dir=VOICES_DIR):
    """
    Scan a voices directory for Piper voice models.

    Returns a list of dicts, one per matched voice, with keys:
      - name: voice name (e.g. 'ar_JO-kareem-low')
      - onnx: path to the .onnx model
      - json: path to the .onnx.json metadata file (if present)
      - sample_rate: sample rate from metadata (if available)
      - speaker: speaker name from metadata (if available)
    """
    if not os.path.isdir(voices_dir):
        print(f"  [voices] Voices dir not found: {voices_dir}")
        return []

    voices = []
    for f in sorted(os.listdir(voices_dir)):
        if not f.endswith(".onnx"):
            continue
        name = f[:-5]  # strip .onnx
        onnx_path = os.path.join(voices_dir, f)
        json_path = os.path.join(voices_dir, name + ".onnx.json")

        meta = {"sample_rate": None, "speaker": None}
        if os.path.exists(json_path):
            try:
                with open(json_path, "r", encoding="utf-8") as fh:
                    data = json.load(fh)
                # Piper metadata schema: {"model": {"sample_rate": ..., "speaker": ...}}
                model = data.get("model", {})
                meta["sample_rate"] = model.get("sample_rate")
                meta["speaker"] = model.get("speaker")
            except Exception as e:
                print(f"  [voices] Warning: could not read {json_path}: {e}")

        voices.append({
            "name": name,
            "onnx": onnx_path,
            "json": json_path,
            "sample_rate": meta["sample_rate"],
            "speaker": meta["speaker"],
        })

    return voices


def format_voice_list(voices):
    """Return a human-readable list of voice names for display."""
    return ", ".join(v["name"] for v in voices)
from pathlib import Path
import re

folder = Path(__file__).resolve().parent

targets = [
    "01_idle_neutral.jpg", "02_idle_soft_smile.jpg", "03_idle_blink_half.jpg", "04_idle_blink_closed.jpg",
    "05_idle_blink_calm.jpg", "06_idle_warm_gaze.jpg", "07_idle_attentive_calm.jpg", "08_idle_head_tilt_slight_left.jpg",
    "09_idle_head_tilt_slight_right.jpg", "10_idle_glance_down_calm.jpg", "11_idle_reflection.jpg", "12_idle_sigh_exhale.jpg",
    "13_listening_attentive.jpg", "14_listening_head_tilt_left.jpg", "15_listening_head_tilt_right.jpg", "16_listening_focused.jpg",
    "17_listening_steady.jpg", "18_listening_nod_down.jpg", "19_listening_nod_up.jpg", "20_listening_receptive_smile.jpg",
    "21_listening_surprised_curious.jpg", "22_listening_engaged.jpg", "23_thinking_upward.jpg", "24_thinking_glance_left.jpg",
    "25_thinking_glance_right.jpg", "26_thinking_skeptical.jpg", "27_thinking_skeptical_brow.jpg", "28_thinking_ponder_tilt.jpg",
    "29_thinking_eyes_closed_focus.jpg", "30_thinking_knowing_smirk.jpg", "31_thinking_squint_analyze.jpg", "32_thinking_eureka_lift.jpg",
    "33_speaking_neutral_pause.jpg", "34_speaking_closed_consonant.jpg", "35_speaking_subtle_consonant.jpg", "36_speaking_soft_low.jpg",
    "37_speaking_open_mid.jpg", "38_speaking_open_wide.jpg", "39_speaking_round_o.jpg", "40_speaking_emphasis.jpg",
    "41_speaking_warm.jpg", "42_speaking_bright_smile.jpg", "43_speaking_warm_closing.jpg", "44_speaking_serious_intense.jpg",
    "45_speaking_suspicious_lean.jpg", "46_speaking_whisper_secret.jpg", "47_speaking_question_brow.jpg", "48_speaking_amused_chuckle.jpg",
]

pattern = re.compile(r"^pose \((\d+)\)\.jpg$", re.IGNORECASE)
numbered = []
for p in folder.iterdir():
    if p.is_file():
        m = pattern.match(p.name)
        if m:
            numbered.append((int(m.group(1)), p))

numbered.sort(key=lambda x: x[0])
assert len(numbered) == 48, f"Expected 48 pose (N).jpg files, found {len(numbered)}"
assert [n for n, _ in numbered] == list(range(1, 49)), "Numbers are not a clean 1..48 sequence"

staged = []
for (n, src), dst_name in zip(numbered, targets):
    tmp = folder / f"__tmp_{n:02d}_{dst_name}"
    src.rename(tmp)
    staged.append((tmp, folder / dst_name))

for tmp, dst in staged:
    tmp.rename(dst)
    if p.is_file():
        m = pattern.match(p.name)
        if m:
            numbered.append((int(m.group(1)), p))

numbered.sort(key=lambda x: x[0])
assert len(numbered) == 48, f"Expected 48 pose (N).jpg files, found {len(numbered)}"
assert [n for n, _ in numbered] == list(range(1, 49)), "Numbers are not a clean 1..48 sequence"

staged = []
for (n, src), dst_name in zip(numbered, targets):
    tmp = folder / f"__tmp_{n:02d}_{dst_name}"
    src.rename(tmp)
    staged.append((tmp, folder / dst_name))

for tmp, dst in staged:
    tmp.rename(dst)
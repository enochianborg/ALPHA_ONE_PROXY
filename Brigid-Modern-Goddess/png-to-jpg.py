from pathlib import Path
from PIL import Image

folder = Path(__file__).resolve().parent

for png_path in sorted(folder.glob("*.png")):
    jpg_path = png_path.with_suffix(".jpg")
    with Image.open(png_path) as img:
        if img.mode in ("RGBA", "LA", "P"):
            bg = Image.new("RGB", img.size, (255, 255, 255))
            rgba = img.convert("RGBA")
            bg.paste(rgba, mask=rgba.split()[-1])
            rgb = bg
        else:
            rgb = img.convert("RGB")
        rgb.save(jpg_path, format="JPEG", quality=92, optimize=True)
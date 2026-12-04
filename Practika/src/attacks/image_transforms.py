from pathlib import Path
from PIL import Image

def jpeg_reencode(source: Path, destination: Path, quality: int) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(source) as im:
        rgb = im.convert("RGB")
        rgb.save(destination, format="JPEG", quality=quality, optimize=False)

def png_roundtrip(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(source) as im:
        im.convert("RGB").save(destination, format="PNG")

def apply_h1_chain(source: Path, output_dir: Path) -> dict[str, str]:
    q90 = output_dir / f"{source.stem}_q90.jpg"
    q70 = output_dir / f"{source.stem}_q70.jpg"
    screenshot = output_dir / f"{source.stem}_screenshot.png"
    jpeg_reencode(source, q90, 90)
    jpeg_reencode(q90, q70, 70)
    png_roundtrip(q70, screenshot)
    return {"jpeg_q90": str(q90), "jpeg_q70": str(q70), "screenshot_png": str(screenshot)}

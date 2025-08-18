from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
import random

DATA_ROOT = Path("data/tft_dataset")  # or data/tft_stars
OUT_DIR = Path("export/preview")
OUT_DIR.mkdir(parents=True, exist_ok=True)

def load_pairs(split="train"):
    img_dir = DATA_ROOT / "images" / split
    lbl_dir = DATA_ROOT / "labels" / split
    pairs = []
    for p in img_dir.glob("*.*"):
        txt = lbl_dir / (p.stem + ".txt")
        if txt.exists():
            pairs.append((p, txt))
    return pairs

def draw_one(img_path: Path, txt_path: Path):
    img = Image.open(img_path).convert("RGB")
    W, H = img.size
    draw = ImageDraw.Draw(img)
    for line in txt_path.read_text().splitlines():
        line = line.strip()
        if not line: continue
        cls, cx, cy, w, h = line.split()
        cls = int(cls); cx=float(cx); cy=float(cy); w=float(w); h=float(h)
        x1 = int((cx - w/2) * W); y1 = int((cy - h/2) * H)
        x2 = int((cx + w/2) * W); y2 = int((cy + h/2) * H)
        draw.rectangle([x1,y1,x2,y2], outline=(255,0,0), width=2)
        draw.text((x1+3, y1+3), str(cls), fill=(255,0,0))
    out = OUT_DIR / f"{img_path.stem}_preview.jpg"
    img.save(out)
    return out

if __name__ == "__main__":
    pairs = load_pairs("train")
    print("pairs:", len(pairs))
    for img_p, txt_p in random.sample(pairs, min(10, len(pairs))):
        out = draw_one(img_p, txt_p)
        print("wrote", out)

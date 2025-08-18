from pathlib import Path
from ultralytics import YOLO
import shutil

ROOT = Path(__file__).resolve().parents[1]
DATA_YAML = ROOT / "data" / "tft_dataset" / "tft_stars.yaml"
IMGSZ = 640
EPOCHS = 40
BATCH = 16
RUNS_DIR = ROOT / "runs"
EXPORT_DIR = ROOT / "export"
EXPORT_DIR.mkdir(exist_ok=True)

def main():
    model = YOLO("yolov8n.pt")
    res = model.train(
        data=str(DATA_YAML),
        imgsz=IMGSZ,
        epochs=EPOCHS,
        batch=BATCH,
        project=str(RUNS_DIR),
        name="tft_stars_yolov8n",
        exist_ok=True,
    )
    best = Path(res.save_dir) / "weights" / "best.pt"
    assert best.exists(), "best.pt not found"

    onnx_path = model.export(format="onnx", opset=12, imgsz=IMGSZ, simplify=True)
    onnx_path = Path(onnx_path)
    dst = EXPORT_DIR / f"tft_stars_yolov8n_{IMGSZ}.onnx"
    shutil.copy2(onnx_path, dst)
    print("[OK] ONNX:", dst)

if __name__ == "__main__":
    main()

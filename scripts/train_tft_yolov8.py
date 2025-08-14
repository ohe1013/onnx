from pathlib import Path
import yaml
from ultralytics import YOLO

# 경로 설정
ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "data" / "tft_dataset"       # <-- 여기에 이미지/라벨이 있어야 함
CLASSES = ROOT / "models" / "classes.txt"     # 줄 순서가 class_id

IMGSZ = 640
EPOCHS = 60
BATCH = 16
RUNS_DIR = ROOT / "runs"
EXPORT_DIR = ROOT / "export"

def make_yaml(dataset_root: Path, classes_path: Path) -> Path:
  names = [ln.strip() for ln in classes_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
  assert len(names) > 0, "classes.txt empty"
  data_yaml = dataset_root / "tft_units.yaml"
  cfg = {
    "path": str(dataset_root),
    "train": "images/train",
    "val": "images/val",
    "names": {i: n for i, n in enumerate(names)}
  }
  data_yaml.write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False), encoding="utf-8")
  print("[OK] wrote", data_yaml)
  return data_yaml

def main():
  EXPORT_DIR.mkdir(exist_ok=True)
  data_yaml = make_yaml(DATASET, CLASSES)

  model = YOLO("yolov8n.pt")  # n/s/m 중 선택. 먼저 n으로 적합성 확인
  results = model.train(
    data=str(data_yaml),
    imgsz=IMGSZ,
    epochs=EPOCHS,
    batch=BATCH,
    project=str(RUNS_DIR),
    name="tft_units_yolov8n",
    exist_ok=True,
    verbose=True
  )

  best = Path(results.save_dir) / "weights" / "best.pt"
  assert best.exists(), f"best.pt not found under {results.save_dir}"
  print("[OK] best.pt:", best)

  # (선택) 검증
  model.val(data=str(data_yaml), imgsz=IMGSZ)

  # ONNX export
  onnx_path = model.export(format="onnx", opset=12, imgsz=IMGSZ, simplify=True)
  onnx_path = Path(onnx_path)
  out = EXPORT_DIR / f"tft_units_yolov8n_{IMGSZ}.onnx"
  out.write_bytes(onnx_path.read_bytes())
  (EXPORT_DIR / "classes.txt").write_text(CLASSES.read_text(encoding="utf-8"), encoding="utf-8")
  print("[OK] Exported ONNX →", out)

if __name__ == "__main__":
  main()

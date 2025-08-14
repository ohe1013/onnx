from pathlib import Path
import onnx
import onnxruntime as ort

onnx_path = Path("export/tft_units_yolov8n_640.onnx")
onnx.checker.check_model(str(onnx_path))
sess = ort.InferenceSession(str(onnx_path), providers=['CPUExecutionProvider'])
print("inputs:", [i.name for i in sess.get_inputs()])
print("outputs:", [o.name for o in sess.get_outputs()])

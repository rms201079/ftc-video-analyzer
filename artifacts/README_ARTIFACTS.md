# Model Artifacts

Place the exported model files from the Colab training pipeline (`scripts/train_pipeline.py`) in this directory:

- `best.onnx` — Exported ONNX model (`imgsz=640`, single class `robot`). **Preferred** backend for CPU inference on Apple Silicon via `onnxruntime`. (Gitignored.)
- `best.pt` — Fine-tuned YOLO11n PyTorch weights. Used as an **automatic fallback** if `best.onnx` is missing or `onnxruntime` is unavailable. (Gitignored.)
- `model_card.json` — Training metadata and validation metrics (`mAP50`, `mAP50-95`, `precision`, `recall`, image counts, epochs). Displayed in the Streamlit sidebar when present.
- `prepare_summary.json` — Optional dataset extraction and auto-labeling summary produced during `--stage prepare`.

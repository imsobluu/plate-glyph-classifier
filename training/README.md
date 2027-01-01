# Training `plate-glyph-classifier`

Contains standalone training and export scripts for both model families in `models/`:

- `train_glyph_cnn.py` — 47-class grayscale CNN for presegmented `36x24` plate glyphs (`plate-glyph-classifier-fp32.onnx`).
- `train_yolo_chars.py` — Multi-scale dynamic-shape YOLOv8n plate character detector with QAT and static INT8 quantization (`plate-characters-yolo-{fp32,int8}.onnx`).

## Setup

```sh
python -m pip install -r training/requirements.txt
```

## Train and export

```sh
# Presegmented glyph CNN
python training/train_glyph_cnn.py --data-npz data/glyphs.npz --out-dir runs/glyph_cnn

# Dynamic YOLOv8n plate-character detector (FP32 + INT8)
python training/train_yolo_chars.py --data-dir data/plate_chars --out-dir runs/yolo_chars
```

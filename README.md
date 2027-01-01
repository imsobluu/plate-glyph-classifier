# Plate Glyph Classifier

Plate character recognition models: a lightweight `36x24` grayscale 47-class glyph CNN (`fp32`) and dynamic multi-scale YOLOv8n plate-character detectors (`yolo_chars_int8` / `yolo_chars_fp32`).

## Model details

- **Status:** Experimental candidate for offline evaluation.
- **Runtime:** ONNX Runtime CPU with one intra-op and one inter-op thread.
- **Default export:** `fp32` (use `--variant` in `infer.py` to select another export).
- **Input convention:** Supply upright pixels; apply EXIF orientation before inference.

| Variant | Artifact | Bytes | Input |
| --- | --- | ---: | --- |
| `fp32` | `models/plate-glyph-classifier-fp32.onnx` | 185,949 | `gray` ['batch', 1, 36, 24] |
| `yolo_chars_int8` | `models/plate-characters-yolo-int8.onnx` | 3,371,230 | `images` ['batch', 3, 'height', 'width'] |
| `yolo_chars_fp32` | `models/plate-characters-yolo-fp32.onnx` | 12,143,230 | `images` ['batch', 3, 'height', 'width'] |

## Inference

Run from a complete repository checkout with Python 3.12:

```sh
python -m pip install -r requirements.txt
shasum -a 256 -c SHA256SUMS
python infer.py input.jpg
```

## Intended uses and out-of-scope uses

- **Intended use:** Recognizing Thai/numeric characters on cropped vehicle license plates (`yolo_chars_*` directly on plate crops; `fp32` on presegmented single-character crops).
- **Out-of-scope use:** Full-frame vehicle plate detection (use `vehicle-plate-detector` first) or general text OCR.

## Training and evaluation

- **Presegmented glyph CNN (`fp32`, `training/train_glyph_cnn.py`):** Trained on 4,309 teacher-labeled crops spanning 42 of 47 classes; **996/1,007 (98.91%)** on held-out glyphs.
- **Dynamic YOLOv8n character detector (`yolo_chars_int8`, `training/train_yolo_chars.py`):** Trained with multi-scale (`384 px`) QAT (DFL in FP32) and static MinMax INT8; achieves **15/24** exact vs runsheet GT (+1 over FP32 teacher), **16/18** exact (**18/18** digits) vs teacher, **11/12** exact (**12/12** digits) on real validation plates, and **36/45** exact (**43/45** digits) on CMU valid — **5.8x faster** than the FP32 teacher (81.0 MiB peak RSS).

See [training/README.md](training/README.md) for training/export scripts and [benchmarks/results.json](benchmarks/results.json) for structured metrics and artifact hashes. Training images and optimizer checkpoints remain outside the repository.

## Limitations and failure modes

- The legacy `fp32` CNN only observed 42 of 47 classes during training and requires external character segmentation.
- `yolo_chars_*` models expect cropped license plate images; heavily blurred, shadowed, or occluded plates degrade Thai consonant accuracy faster than digits.
- Note the mixed third-party licensing: `plate-characters-yolo-*.onnx` is YOLOv8-derived (AGPL-3.0).

## Provenance

Legacy glyph CNN trained from scratch on teacher-labeled crops. Dynamic character detector variants (`plate-characters-yolo-*.onnx`) are fine-tuned from [Ultralytics YOLOv8n](https://github.com/ultralytics/ultralytics) (GNU AGPL v3). Training code is in [training/README.md](training/README.md).

[GitHub project](https://github.com/imsobluu/plate-glyph-classifier)

## License

The repository code and `plate-glyph-classifier-fp32.onnx` are licensed under the [Apache License 2.0](https://huggingface.co/imsobluu/plate-glyph-classifier/blob/main/LICENSE). The `plate-characters-yolo-*.onnx` variants and `training/train_yolo_chars.py` derive from Ultralytics YOLOv8 and remain subject to GNU AGPL-3.0.

## Citation

```bibtex
@misc{imsobluu2026_plate_glyph_classifier,
  title  = {Plate Glyph Classifier},
  author = {imsobluu},
  year   = {2026},
  url    = {https://huggingface.co/imsobluu/plate-glyph-classifier}
}
```

[Architecture](ARCHITECTURE.md) · [Agent guide](AGENTS.md) · [Contributing](CONTRIBUTING.md) · [Model card](docs/MODEL_CARD.md) · [Training](training/README.md) · [Results](benchmarks/results.json) · [License](LICENSE)

---
license: apache-2.0
library_name: onnx
pipeline_tag: image-classification
tags:
  - onnxruntime
  - experimental
---
# Plate Glyph Classifier

Grayscale CNN for a presegmented plate character.

## Model details

- **Status** Experimental candidate for offline evaluation.
- **Runtime** ONNX Runtime CPU with one intra-op and one inter-op thread.
- **Input** Float32 NCHW, ['dynamic', 1, 36, 24]. Supply upright pixels. EXIF rotation is left to the caller.
- **Default export** `fp32`. Use `--variant` to select an export.
- **Scope** Independent production accuracy and end-to-end latency remain unverified.

| Variant | Artifact | Bytes |
| --- | --- | ---: |
| fp32 | models/plate-glyph-classifier-fp32.onnx | 185,949 |

## Inference

Run from a complete repository checkout with Python 3.12.

```sh
python -m pip install -r requirements.txt
shasum -a 256 -c SHA256SUMS
python infer.py input.jpg
```

## Training and evaluation

Training used 4,309 teacher-labeled crops spanning 42 of 47 classes.

996/1,007 on held-out glyphs. Returns a teacher class ID. Segmentation and sequence assembly are separate.

The repository contains a training summary and inference artifacts. Training data and optimizer state remain outside the repository. Use independent labels before making automated decisions.

## Provenance

Training used internally prepared examples. The exported classifier operates on the preprocessed input described above.

[GitHub project](https://github.com/imsobluu/plate-glyph-classifier)

## License

The code and model weights are licensed under the [Apache License 2.0](https://huggingface.co/imsobluu/plate-glyph-classifier/blob/main/LICENSE). Third-party materials retain their respective licenses.

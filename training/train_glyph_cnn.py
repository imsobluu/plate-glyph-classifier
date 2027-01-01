#!/usr/bin/env python3
"""Train and export the 47-class presegmented plate-glyph grayscale CNN (36x24 -> 47 logits).

Expected dataset file under ``--data-npz`` (``data/glyphs.npz``):
  - ``x``: uint8 array of shape ``(N, 36, 24)``
  - ``y``: int64 class IDs in ``[0, 46]``
  - ``val_mask`` (optional boolean array of length ``N``; if omitted, uses deterministic 80/20 split)
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from torch import nn


class GlyphCNN(nn.Module):
    def __init__(self, num_classes: int = 47):
        super().__init__()
        layers: list[nn.Module] = []
        in_ch = 1
        for out_ch in (16, 32, 48):
            layers.extend([
                nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(out_ch),
                nn.ReLU(),
                nn.MaxPool2d(2),
            ])
            in_ch = out_ch
        self.features = nn.Sequential(*layers)
        # 36x24 after three 2x2 pools -> 4x3x48 = 576
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(0.15), nn.Linear(48 * 4 * 3, num_classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x - x.mean((2, 3), keepdim=True)
        x = x / torch.sqrt(x.square().mean((2, 3), keepdim=True) + 0.001)
        return self.head(self.features(x))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-npz", type=Path, default=Path("data/glyphs.npz"))
    parser.add_argument("--out-dir", type=Path, default=Path("runs/glyph_cnn"))
    parser.add_argument("--epochs", type=int, default=22)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    data = np.load(args.data_npz)
    x = torch.tensor(data["x"][:, None], dtype=torch.float32) / 255.0
    y = torch.tensor(data["y"], dtype=torch.long)
    if "val_mask" in data:
        va = torch.tensor(data["val_mask"], dtype=torch.bool)
    else:
        perm = torch.randperm(len(x))
        va = torch.zeros(len(x), dtype=torch.bool)
        va[perm[: max(1, len(x) // 5)]] = True
    tr = ~va

    model = GlyphCNN(num_classes=47)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    for epoch in range(args.epochs):
        model.train()
        for ids in torch.where(tr)[0][torch.randperm(int(tr.sum()))].split(args.batch_size):
            batch = x[ids]
            shift = tuple(torch.randint(-1, 2, (2,)).tolist())
            batch = torch.roll(batch, shift, dims=(2, 3))
            opt.zero_grad()
            loss = nn.functional.cross_entropy(model(batch + torch.randn_like(batch) * 0.025), y[ids])
            loss.backward()
            opt.step()
        if epoch == args.epochs - 3:
            opt.param_groups[0]["lr"] = args.lr * 0.15

    model.eval()
    with torch.no_grad():
        val_logits = torch.cat([model(b) for b in x[va].split(args.batch_size)])
        correct = int((val_logits.argmax(1) == y[va]).sum())
    print(f"Holdout accuracy: {correct}/{int(va.sum())} ({100.0 * correct / int(va.sum()):.2f}%)")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    onnx_path = args.out_dir / "plate-glyph-classifier-fp32.onnx"
    torch.onnx.export(
        model,
        x[:1],
        str(onnx_path),
        dynamo=False,
        opset_version=17,
        input_names=["gray"],
        output_names=["logits"],
        dynamic_axes={"gray": {0: "batch"}, "logits": {0: "batch"}},
    )
    onnx.checker.check_model(str(onnx_path))
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    probe = x[va][:8].numpy()
    np.testing.assert_allclose(sess.run(None, {"gray": probe})[0], val_logits[:8].numpy(), atol=2e-4)
    print(f"Exported and verified {onnx_path} ({onnx_path.stat().st_size:,} B)")


if __name__ == "__main__":
    main()

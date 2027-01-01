#!/usr/bin/env python3
"""GPU Script for Distilled Compact Plate-Characters Detector (YOLOv8n, 47 Thai+Digit Classes,
Dynamic H/W ONNX [1,3,H,W] -> [1,51,anchors], Fused-Conv QAT + Static QDQ INT8).

Exact contract parity with media-vision/src/readers.rs & detection.rs ('plate-characters'):
  - 47 classes sorted lexicographically by string index "0".."46" mapping to:
    "0123456789กขคฆงจฉชฌญฎฐฒณดตถทธนบผพฟภมยรลวศษสหฬอฮ"
  - Dynamic H/W rect letterbox input [1,3,H,W] (pad 114/255, RGB/255, stride-32)
  - Output 'output0': [1, 51, anchors] (cx, cy, w, h in input pixel coords + 47 class scores)
  - Strictly consumes ONLY D5-hygiene-clean & timed01-excluded crops + synthetic Thai plates.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import copy
import hashlib
import io
import json
import math
import os
import random
import re
import subprocess
import time
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import onnx
import onnxruntime as ort
from onnxruntime.quantization import (
    CalibrationDataReader,
    CalibrationMethod,
    QuantFormat,
    QuantType,
    quantize_static,
)
from onnxruntime.quantization.shape_inference import quant_pre_process
from PIL import Image, ImageDraw, ImageFont
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from ultralytics import YOLO
from ultralytics.cfg import get_cfg

cv2.setNumThreads(1)
ort.disable_telemetry_events()
torch.backends.cudnn.benchmark = True
torch.set_float32_matmul_precision("high")

# Exact 47-class mapping from media-vision/src/readers.rs
CLASS_LABELS = sorted(str(i) for i in range(47))
THAI_SYMBOLS = "0123456789กขคฆงจฉชฌญฎฐฒณดตถทธนบผพฟภมยรลวศษสหฬอฮ"
CLASS_ID_TO_CHAR = [THAI_SYMBOLS[int(lbl)] for lbl in CLASS_LABELS]
CHAR_TO_CLASS_ID = {ch: cid for cid, ch in enumerate(CLASS_ID_TO_CHAR)}
THAI_CONSONANTS = list(THAI_SYMBOLS[10:])
DIGITS = list("0123456789")

PROVINCES = [
    "กรุงเทพมหานคร", "สมุทรปราการ", "ชลบุรี", "นครราชสีมา", "เชียงใหม่",
    "ระยอง", "ปทุมธานี", "พระนครศรีอยุธยา", "นนทบุรี", "สมุทรสาคร",
    "สระบุรี", "ขอนแก่น", "สงขลา", "สุราษฎร์ธานี", "นครปฐม",
    "ฉะเชิงเทรา", "อุดรธานี", "พิษณุโลก", "ราชบุรี", "นครสวรรค์",
]

_RE_SPACES = re.compile(r"\s+")
_RE_NUMERIC = re.compile(r"^(?P<left>\d{1,3})-(?P<right>\d{3,4})$")
_RE_THAI = re.compile(r"^(?P<lead>\d?)(?P<prefix>[ก-ฮ]{1,3})(?P<digits>\d{2,4})$")
_RE_LATIN = re.compile(r"^(?P<prefix>[A-Z]{1,3})(?P<digits>\d{3,4})$")


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def normalize_plate(text: str) -> str | None:
    raw = text.strip()
    if not raw:
        return None
    comp = _RE_SPACES.sub("", raw).upper().replace("\u2013", "-").replace("\u2014", "-").replace("_", "")
    m = _RE_NUMERIC.match(comp)
    if m:
        return f"{m.group('left')}-{m.group('right')}"
    collapsed = comp.replace("-", "")
    m = _RE_THAI.match(collapsed)
    if m:
        return f"{m.group('lead')}{m.group('prefix')}{m.group('digits')}"
    m = _RE_LATIN.match(collapsed)
    if m:
        return f"{m.group('prefix')}{m.group('digits')}"
    return None


def digits_only(s: str | None) -> str:
    return re.sub(r"[^0-9]", "", s or "")


def upscale_plate_crop(im: Image.Image) -> Image.Image:
    w, h = im.size
    scale = min(4.0, max(1.0, 600.0 / float(w)))
    nw, nh = int(round(w * scale)), int(round(h * scale))
    if (nw, nh) == (w, h):
        return im.convert("RGB")
    return im.convert("RGB").resize((nw, nh), Image.Resampling.LANCZOS)


def preprocess_rect_yolo(im_rgb: np.ndarray, size: int) -> tuple[np.ndarray, tuple[int, int, int, int, float, int, int]]:
    """Rect stride-32 letterbox matching media-vision/src/vision/preprocess.rs::yolo."""
    ih, iw = im_rgb.shape[:2]
    scale = min(float(size) / float(ih), float(size) / float(iw))
    rw = max(1, int(round(float(iw) * scale)))
    rh = max(1, int(round(float(ih) * scale)))
    dw = (size - rw) % 32
    dh = (size - rh) % 32
    left = int(round(float(dw) / 2.0 - 0.1))
    top = int(round(float(dh) / 2.0 - 0.1))
    w, h = rw + dw, rh + dh
    resized = cv2.resize(im_rgb, (rw, rh), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((h, w, 3), 114, dtype=np.uint8)
    canvas[top : top + rh, left : left + rw] = resized
    tensor = np.ascontiguousarray(canvas.transpose(2, 0, 1)[None], dtype=np.float32) / np.float32(255.0)
    return tensor, (iw, ih, w, h, scale, left, top)


def box_iou(a, b) -> float:
    inter = max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    ua = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    ub = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / max(1e-12, ua + ub - inter)


def decode_plate_chars(
    raw_out: np.ndarray,
    in_shape: tuple[int, int, int, int],
    orig_w: int,
    orig_h: int,
    conf_thr: float = 0.30,
    iou_thr: float = 0.70,
    class_agnostic: bool = False,
) -> list[dict]:
    out = np.asarray(raw_out[0], dtype=np.float32)
    cls_scores = out[4:51]
    cids = np.argmax(cls_scores, axis=0)
    scores = cls_scores[cids, np.arange(out.shape[1])]
    keep = np.flatnonzero(scores > conf_thr)
    if keep.size == 0:
        return []
    cx, cy, bw, bh = out[0, keep], out[1, keep], out[2, keep], out[3, keep]
    ks, kc = scores[keep], cids[keep]
    boxes = np.stack([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], axis=1)
    order = np.argsort(-ks)
    selected = []
    for idx in order[:30000]:
        b = boxes[idx]
        c = int(kc[idx])
        if all(
            (not class_agnostic and c != s["class_id"]) or box_iou(b, s["_b"]) <= iou_thr
            for s in selected
        ):
            selected.append({"_b": b, "score": float(ks[idx]), "class_id": c})
            if len(selected) == 300:
                break
    in_h, in_w = float(in_shape[2]), float(in_shape[3])
    gain = min(in_h / float(orig_h), in_w / float(orig_w))
    pad_x = round((in_w - round(orig_w * gain)) / 2.0 - 0.1)
    pad_y = round((in_h - round(orig_h * gain)) / 2.0 - 0.1)
    res = []
    for s in selected:
        b = s["_b"]
        x1 = float(np.clip((b[0] - pad_x) / gain, 0.0, orig_w))
        y1 = float(np.clip((b[1] - pad_y) / gain, 0.0, orig_h))
        x2 = float(np.clip((b[2] - pad_x) / gain, 0.0, orig_w))
        y2 = float(np.clip((b[3] - pad_y) / gain, 0.0, orig_h))
        if x2 > x1 and y2 > y1:
            res.append({
                "xyxy": [x1, y1, x2, y2],
                "score": s["score"],
                "class_id": s["class_id"],
                "character": CLASS_ID_TO_CHAR[s["class_id"]],
            })
    res.sort(key=lambda d: d["xyxy"][0])
    return res


def chars_to_reading(dets: list[dict]) -> tuple[str | None, str]:
    raw = "".join(d["character"] for d in sorted(dets, key=lambda x: x["xyxy"][0]))
    return normalize_plate(raw), raw


# ==============================================================================
# Stage 0: Teacher Pseudo-Labeling + Synthetic Thai License Plate Generation
# ==============================================================================
def find_thai_fonts() -> list[str]:
    roots = [Path("/usr/share/fonts"), Path("/usr/local/share/fonts")]
    found = []
    for r in roots:
        if not r.exists():
            continue
        for p in r.rglob("*.ttf"):
            nm = p.name.lower()
            if any(k in nm for k in ("garuda", "loma", "waree", "umpush", "tlwg", "thai", "norasi", "kinnari", "sawasdee", "purisa")):
                if "oblique" not in nm and "italic" not in nm:
                    found.append(str(p))
    return sorted(set(found))


@lru_cache(maxsize=256)
def load_font(path: str, size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(path, size)


_WORKER_TEACHER = None


def _init_teacher_worker(onnx_path: str):
    global _WORKER_TEACHER
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    opts.enable_cpu_mem_arena = False
    _WORKER_TEACHER = ort.InferenceSession(onnx_path, opts, providers=["CPUExecutionProvider"])


def _label_one_crop(args_tuple):
    rec, data_dir_str, is_val = args_tuple
    data_dir = Path(data_dir_str)
    if rec["is_negative"]:
        return {**rec, "boxes": [], "teacher_norm": None, "teacher_raw": ""}
    im = Image.open(data_dir / rec["rel_path"]).convert("RGB")
    ups = upscale_plate_crop(im)
    arr = np.asarray(ups, dtype=np.uint8)
    tensor, (iw, ih, _, _, _, _, _) = preprocess_rect_yolo(arr, 640)
    raw_out = _WORKER_TEACHER.run(["output0"], {"images": tensor})[0]
    dets = decode_plate_chars(raw_out, tensor.shape, iw, ih, conf_thr=0.30, iou_thr=0.70, class_agnostic=False)
    norm, raw_str = chars_to_reading(dets)
    if not is_val:
        # Clean pseudo-labels for training: remove cross-class duplicates (iou>0.60) and low-conf noise
        clean_dets = decode_plate_chars(raw_out, tensor.shape, iw, ih, conf_thr=0.38, iou_thr=0.60, class_agnostic=True)
    else:
        clean_dets = dets
    boxes = []
    for d in clean_dets:
        x1, y1, x2, y2 = d["xyxy"]
        boxes.append([
            int(d["class_id"]),
            (x1 + x2) / (2.0 * iw),
            (y1 + y2) / (2.0 * ih),
            (x2 - x1) / float(iw),
            (y2 - y1) / float(ih),
        ])
    return {
        **rec,
        "ups_wh": [iw, ih],
        "boxes": boxes,
        "teacher_norm": norm,
        "teacher_raw": raw_str,
    }


def _gen_synth_batch(args_tuple):
    start_id, count, out_dir_str, fonts, glyph_path_str, bg_paths, seed = args_tuple
    out_dir = Path(out_dir_str)
    rng = np.random.default_rng(seed)
    gdata = np.load(glyph_path_str, allow_pickle=False)
    gx, gy = gdata["x"], gdata["y"]
    glyphs_by_cls: dict[int, list[int]] = {}
    for i, c in enumerate(gy.tolist()):
        glyphs_by_cls.setdefault(int(c), []).append(i)

    records = []
    for k in range(count):
        sid = start_id + k
        plate_kind = rng.random()
        # Base plate dimensions ~ 440 x 210 (authentic Thai 2:1 plate!)
        pw = int(rng.integers(380, 500))
        ph = int(round(pw * float(rng.uniform(0.44, 0.56))))

        # Background colors
        if plate_kind < 0.44:
            # Commercial Thai truck plate (yellow or white): DD-DDDD
            is_yellow = rng.random() < 0.65
            if is_yellow:
                bg_col = (int(rng.integers(215, 252)), int(rng.integers(178, 225)), int(rng.integers(25, 85)))
            else:
                bg_col = (int(rng.integers(215, 248)), int(rng.integers(215, 248)), int(rng.integers(210, 245)))
            ink_col = (int(rng.integers(10, 48)), int(rng.integers(10, 48)), int(rng.integers(10, 48)))
            left_n = 2
            right_n = 4
            chars = [DIGITS[int(rng.integers(0, 10))] for _ in range(left_n)] + ["-"] + [DIGITS[int(rng.integers(0, 10))] for _ in range(right_n)]
            use_real_glyphs = False
        elif plate_kind < 0.90:
            # Passenger / pickup Thai plate: [D]CC DDDD (uniform across ALL 37 Thai consonants!)
            bg_col = (int(rng.integers(212, 250)), int(rng.integers(214, 250)), int(rng.integers(212, 250)))
            ink_pick = rng.random()
            if ink_pick < 0.72:
                ink_col = (int(rng.integers(10, 48)), int(rng.integers(10, 48)), int(rng.integers(10, 48)))
            elif ink_pick < 0.90:
                # Pickup green text
                ink_col = (int(rng.integers(12, 48)), int(rng.integers(85, 145)), int(rng.integers(25, 70)))
            else:
                # Van blue text
                ink_col = (int(rng.integers(15, 55)), int(rng.integers(45, 95)), int(rng.integers(125, 195)))
            has_lead = rng.random() < 0.75
            n_dig = int(rng.choice([3, 4], p=[0.20, 0.80]))
            # Guarantee balanced coverage across ALL 37 consonants (round-robin + random!)
            c1 = THAI_CONSONANTS[(sid * 2) % len(THAI_CONSONANTS)] if rng.random() < 0.65 else THAI_CONSONANTS[int(rng.integers(0, len(THAI_CONSONANTS)))]
            c2 = THAI_CONSONANTS[(sid * 2 + 1) % len(THAI_CONSONANTS)] if rng.random() < 0.65 else THAI_CONSONANTS[int(rng.integers(0, len(THAI_CONSONANTS)))]
            chars = ([DIGITS[int(rng.integers(1, 10))]] if has_lead else []) + [c1, c2, " "] + [DIGITS[int(rng.integers(0, 10))] for _ in range(n_dig)]
            use_real_glyphs = False
        else:
            # Real-glyph composited plate from clean_glyphs.npz!
            bg_col = (int(rng.integers(210, 245)), int(rng.integers(210, 245)), int(rng.integers(205, 242)))
            ink_col = (20, 20, 20)
            avail_thai = [c for c in glyphs_by_cls if not CLASS_ID_TO_CHAR[c].isdigit()]
            avail_dig = [c for c in glyphs_by_cls if CLASS_ID_TO_CHAR[c].isdigit()]
            has_lead = rng.random() < 0.65
            c_ids = ([int(rng.choice(avail_dig))] if has_lead else []) + [int(rng.choice(avail_thai)), int(rng.choice(avail_thai))] + [int(rng.choice(avail_dig)) for _ in range(4)]
            chars = [CLASS_ID_TO_CHAR[c] for c in c_ids]
            use_real_glyphs = True

        # Create plate canvas with surrounding truck/bumper margin (0..18%)
        pad_l = int(pw * float(rng.uniform(0.02, 0.16)))
        pad_r = int(pw * float(rng.uniform(0.02, 0.16)))
        pad_t = int(ph * float(rng.uniform(0.03, 0.22)))
        pad_b = int(ph * float(rng.uniform(0.03, 0.22)))
        cw, ch = pw + pad_l + pad_r, ph + pad_t + pad_b

        if bg_paths and rng.random() < 0.50:
            try:
                bgp = bg_paths[int(rng.integers(0, len(bg_paths)))]
                with Image.open(bgp) as bim:
                    canvas = bim.convert("RGB").resize((cw, ch), Image.Resampling.BILINEAR)
            except Exception:
                canvas = Image.new("RGB", (cw, ch), (int(rng.integers(30, 190)), int(rng.integers(30, 190)), int(rng.integers(30, 190))))
        else:
            canvas = Image.new("RGB", (cw, ch), (int(rng.integers(25, 210)), int(rng.integers(25, 210)), int(rng.integers(25, 210))))

        draw = ImageDraw.Draw(canvas)
        # Plate rectangle + black border
        x0, y0, x1, y1 = pad_l, pad_t, pad_l + pw, pad_t + ph
        bdr_w = max(2, int(round(ph * float(rng.uniform(0.02, 0.04)))))
        draw.rounded_rectangle([x0, y0, x1, y1], radius=max(4, ph // 18), fill=bg_col, outline=ink_col, width=bdr_w)

        # Optional mounting bolts/screws
        if rng.random() < 0.65:
            r_bolt = max(2, ph // 38)
            bolt_col = (int(rng.integers(60, 140)),) * 3
            for bx in (x0 + int(pw * 0.20), x0 + int(pw * 0.80)):
                by = y0 + int(ph * 0.12)
                draw.ellipse([bx - r_bolt, by - r_bolt, bx + r_bolt, by + r_bolt], fill=bolt_col)

        # Render main characters on upper ~58% of plate + exact tight ink bounding boxes
        boxes_px = []  # [cls, x1, y1, x2, y2]
        font_path = fonts[int(rng.integers(0, len(fonts)))]
        # Size main glyphs to ~44-56% of plate height
        fsize = int(round(ph * float(rng.uniform(0.46, 0.60))))
        font_main = load_font(font_path, max(20, fsize))

        if not use_real_glyphs:
            # Measure each glyph tightly via temporary alpha mask
            glyph_infos = []
            total_w = 0.0
            gap = pw * float(rng.uniform(0.015, 0.032))
            for ch_s in chars:
                if ch_s == " ":
                    glyph_infos.append((" ", None, pw * float(rng.uniform(0.04, 0.08)), 0))
                    total_w += glyph_infos[-1][2]
                    continue
                bbox = font_main.getbbox(ch_s)
                if bbox is None or bbox[2] <= bbox[0] or bbox[3] <= bbox[1]:
                    continue
                gw = bbox[2] - bbox[0]
                gh = bbox[3] - bbox[1]
                glyph_infos.append((ch_s, bbox, float(gw), float(gh)))
                total_w += gw + gap
            total_w = max(1.0, total_w - gap)
            avail_w = pw * float(rng.uniform(0.80, 0.90))
            fit_scale = min(1.0, avail_w / total_w)
            if fit_scale < 0.98:
                fsize = max(18, int(round(fsize * fit_scale)))
                font_main = load_font(font_path, fsize)
                glyph_infos = []
                total_w = 0.0
                for ch_s in chars:
                    if ch_s == " ":
                        wsp = pw * float(rng.uniform(0.04, 0.075))
                        glyph_infos.append((" ", None, wsp, 0.0))
                        total_w += wsp
                        continue
                    bbox = font_main.getbbox(ch_s)
                    if bbox is None or bbox[2] <= bbox[0] or bbox[3] <= bbox[1]:
                        continue
                    gw, gh = float(bbox[2] - bbox[0]), float(bbox[3] - bbox[1])
                    glyph_infos.append((ch_s, bbox, gw, gh))
                    total_w += gw + gap
                total_w = max(1.0, total_w - gap)

            cur_x = x0 + (pw - total_w) * 0.5
            base_cy = y0 + ph * float(rng.uniform(0.35, 0.42))
            for ch_s, bbox, gw, gh in glyph_infos:
                if ch_s == " ":
                    cur_x += gw
                    continue
                gx1 = cur_x
                gy1 = base_cy - gh * 0.5
                # Draw using offset -bbox[0], -bbox[1] so top-left of ink lands exactly at (gx1, gy1)!
                draw.text((gx1 - bbox[0], gy1 - bbox[1]), ch_s, fill=ink_col, font=font_main)
                if ch_s in CHAR_TO_CLASS_ID:
                    # Small 2px padding matching teacher box tightness
                    boxes_px.append([
                        CHAR_TO_CLASS_ID[ch_s],
                        max(0.0, gx1 - 1.5),
                        max(0.0, gy1 - 1.5),
                        min(float(cw), gx1 + gw + 1.5),
                        min(float(ch), gy1 + gh + 1.5),
                    ])
                cur_x += gw + gap
        else:
            # Real-glyph compositing
            n_c = len(chars)
            gw_t = int(pw * 0.84 / max(1, n_c + 0.5))
            gh_t = int(ph * float(rng.uniform(0.42, 0.52)))
            gap = int(pw * 0.015)
            total_w = n_c * gw_t + (n_c - 1) * gap + int(gw_t * 0.4)
            cur_x = x0 + max(4, (pw - total_w) // 2)
            gy1 = y0 + int(ph * float(rng.uniform(0.14, 0.22)))
            for idx_c, ch_s in enumerate(chars):
                cid = CHAR_TO_CLASS_ID[ch_s]
                g_idx = int(rng.choice(glyphs_by_cls[cid]))
                patch_gray = gx[g_idx]  # (36, 24) uint8
                patch_r = cv2.resize(patch_gray, (gw_t, gh_t), interpolation=cv2.INTER_LINEAR)
                # Blend dark strokes onto plate bg
                alpha = np.clip((215.0 - patch_r.astype(np.float32)) / 180.0, 0.0, 1.0)
                c_np = np.asarray(canvas, dtype=np.float32).copy()
                roi = c_np[gy1 : gy1 + gh_t, cur_x : cur_x + gw_t]
                c_np[gy1 : gy1 + gh_t, cur_x : cur_x + gw_t] = roi * (1.0 - alpha[:, :, None]) + np.array(ink_col, dtype=np.float32) * alpha[:, :, None]
                canvas = Image.fromarray(np.clip(c_np, 0, 255).astype(np.uint8))
                draw = ImageDraw.Draw(canvas)
                boxes_px.append([cid, float(cur_x), float(gy1), float(cur_x + gw_t), float(gy1 + gh_t)])
                cur_x += gw_t + gap + (int(gw_t * 0.35) if idx_c == (len(chars) - 5) else 0)

        # Render UNLABELED Thai province line on bottom ~28% of plate (critical negative distractor!)
        if rng.random() < 0.90:
            prov = PROVINCES[int(rng.integers(0, len(PROVINCES)))]
            pfsize = max(12, int(round(ph * float(rng.uniform(0.15, 0.22)))))
            pfont = load_font(font_path, pfsize)
            pb = pfont.getbbox(prov)
            if pb and pb[2] > pb[0]:
                pw_t, ph_t = pb[2] - pb[0], pb[3] - pb[1]
                px = x0 + (pw - pw_t) * 0.5
                py = y0 + ph * float(rng.uniform(0.68, 0.78))
                draw.text((px - pb[0], py - pb[1]), prov, fill=ink_col, font=pfont)

        # Convert to numpy + apply realistic camera degradations (perspective, rotation, lighting, blur, JPEG)
        arr = np.asarray(canvas, dtype=np.uint8)
        if rng.random() < 0.85:
            # Mild perspective warp + transform GT boxes
            j = float(rng.uniform(0.02, 0.075))
            src_pts = np.array([[0, 0], [cw, 0], [cw, ch], [0, ch]], dtype=np.float32)
            dst_pts = src_pts + np.array([
                [rng.uniform(-j, j) * cw, rng.uniform(-j, j) * ch],
                [rng.uniform(-j, j) * cw, rng.uniform(-j, j) * ch],
                [rng.uniform(-j, j) * cw, rng.uniform(-j, j) * ch],
                [rng.uniform(-j, j) * cw, rng.uniform(-j, j) * ch],
            ], dtype=np.float32)
            H_mat = cv2.getPerspectiveTransform(src_pts, dst_pts)
            arr = cv2.warpPerspective(arr, H_mat, (cw, ch), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            new_b = []
            for cid, bx1, by1, bx2, by2 in boxes_px:
                pts = np.array([[[bx1, by1], [bx2, by1], [bx2, by2], [bx1, by2]]], dtype=np.float32)
                tpts = cv2.perspectiveTransform(pts, H_mat)[0]
                nx1, ny1 = float(np.clip(tpts[:, 0].min(), 0, cw)), float(np.clip(tpts[:, 1].min(), 0, ch))
                nx2, ny2 = float(np.clip(tpts[:, 0].max(), 0, cw)), float(np.clip(tpts[:, 1].max(), 0, ch))
                if nx2 - nx1 >= 4 and ny2 - ny1 >= 6:
                    new_b.append([cid, nx1, ny1, nx2, ny2])
            boxes_px = new_b

        # Illumination gradient / glare / blur / low-res simulation
        arr_f = arr.astype(np.float32)
        if rng.random() < 0.70:
            # Directional shadow or brightness gradient
            gx_l = np.linspace(float(rng.uniform(0.65, 1.15)), float(rng.uniform(0.65, 1.15)), cw, dtype=np.float32)[None, :, None]
            gy_l = np.linspace(float(rng.uniform(0.80, 1.12)), float(rng.uniform(0.80, 1.12)), ch, dtype=np.float32)[:, None, None]
            arr_f = np.clip(arr_f * gx_l * gy_l + float(rng.uniform(-20, 20)), 0, 255)
        if rng.random() < 0.25:
            gx_c, gy_c = float(rng.uniform(0.1, 0.9) * cw), float(rng.uniform(0.1, 0.9) * ch)
            sig = float(rng.uniform(15.0, 60.0))
            yy, xx = np.ogrid[:ch, :cw]
            blob = np.exp(-((xx - gx_c) ** 2 + (yy - gy_c) ** 2) / (2.0 * sig * sig)).astype(np.float32)
            arr_f = np.clip(arr_f + blob[:, :, None] * float(rng.uniform(35, 95)), 0, 255)
        if rng.random() < 0.45:
            # Simulate distant truck plate downscale -> Lanczos upscale!
            dw_s = int(rng.integers(75, 280))
            dh_s = max(24, int(round(dw_s * ch / float(cw))))
            tmp = cv2.resize(arr_f.astype(np.uint8), (dw_s, dh_s), interpolation=cv2.INTER_AREA)
            arr_f = cv2.resize(tmp, (cw, ch), interpolation=cv2.INTER_CUBIC).astype(np.float32)
        if rng.random() < 0.25:
            arr_f = cv2.GaussianBlur(arr_f, (3, 3), 0.0)
        if rng.random() < 0.30:
            noise = rng.normal(0.0, float(rng.uniform(2.0, 9.0)), arr_f.shape).astype(np.float32)
            arr_f = np.clip(arr_f + noise, 0, 255)

        img_u8 = arr_f.astype(np.uint8)
        fname = f"synth/s{sid:05d}.jpg"
        Image.fromarray(img_u8).save(out_dir / fname, format="JPEG", quality=int(rng.integers(55, 95)))
        boxes_yolo = [
            [int(cid), (bx1 + bx2) / (2.0 * cw), (by1 + by2) / (2.0 * ch), (bx2 - bx1) / float(cw), (by2 - by1) / float(ch)]
            for cid, bx1, by1, bx2, by2 in boxes_px
        ]
        if boxes_yolo:
            records.append({"rel_path": fname, "source": "synth_thai", "is_negative": False, "boxes": boxes_yolo})
    return records


def prepare_dataset(data_dir: Path, cache_dir: Path, n_synth: int = 4500) -> None:
    t0 = time.time()
    cache_dir.mkdir(parents=True, exist_ok=True)
    (cache_dir / "synth").mkdir(exist_ok=True)

    fonts = find_thai_fonts()
    print(f"[prep] Found {len(fonts)} Thai fonts: {[Path(f).name for f in fonts[:8]]}", flush=True)
    assert len(fonts) >= 1, "No Thai fonts found! Install fonts-tlwg-* or fonts-noto-*"

    train_raw = json.loads((data_dir / "train_crops.json").read_text())
    val_raw = json.loads((data_dir / "val_crops.json").read_text())
    cal_raw = json.loads((data_dir / "cal_crops.json").read_text())
    teacher_onnx = str(data_dir / "teacher_fp32.onnx")

    n_workers = min(10, os.cpu_count() or 4)
    print(f"[prep] Pseudo-labeling {len(train_raw)} train + {len(val_raw)} val crops with teacher_fp32 across {n_workers} workers...", flush=True)
    with concurrent.futures.ProcessPoolExecutor(max_workers=n_workers, initializer=_init_teacher_worker, initargs=(teacher_onnx,)) as ex:
        train_labeled = list(ex.map(_label_one_crop, [(r, str(data_dir), False) for r in train_raw]))
        val_labeled = list(ex.map(_label_one_crop, [(r, str(data_dir), True) for r in val_raw]))

    # Filter real training crops cleanly
    kept_real = []
    cls_counts = np.zeros(47, dtype=np.int64)
    for r in train_labeled:
        src = r["source"]
        if r["is_negative"]:
            kept_real.append(r)
            continue
        nb = len(r["boxes"])
        if src in ("lh_clean", "cmu_train") and nb >= 2:
            kept_real.append(r)
        elif src == "vrp_train" and nb >= 4:
            kept_real.append(r)
        for b in r["boxes"]:
            cls_counts[int(b[0])] += 1

    print(
        f"[prep] Real labeled kept={len(kept_real)}/{len(train_labeled)} "
        f"(lh={sum(r['source']=='lh_clean' for r in kept_real)}, cmu={sum(r['source']=='cmu_train' for r in kept_real)}, "
        f"vrp={sum(r['source']=='vrp_train' for r in kept_real)}, neg={sum(r['is_negative'] for r in kept_real)}) "
        f"val={len(val_labeled)} (val_readable={sum(r['teacher_norm'] is not None for r in val_labeled)})",
        flush=True,
    )

    # Generate synthetic Thai license plates across CPU cores
    bg_paths = [str(data_dir / r["rel_path"]) for r in train_raw if r["is_negative"]]
    per_w = n_synth // n_workers
    tasks = [
        (i * per_w, per_w if i < n_workers - 1 else n_synth - i * per_w, str(cache_dir), fonts, str(data_dir / "clean_glyphs.npz"), bg_paths, 1000 + i * 7919)
        for i in range(n_workers)
    ]
    print(f"[prep] Generating {n_synth} realistic synthetic Thai plates across {n_workers} cores...", flush=True)
    synth_recs = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=n_workers) as ex:
        for chunk in ex.map(_gen_synth_batch, tasks):
            synth_recs.extend(chunk)
    for r in synth_recs:
        for b in r["boxes"]:
            cls_counts[int(b[0])] += 1
    print(
        f"[prep] Generated {len(synth_recs)} synthetic plates in {time.time()-t0:.1f}s! "
        f"Class coverage: {int((cls_counts > 0).sum())}/47 classes, min_per_cls={int(cls_counts.min())}, median={int(np.median(cls_counts))}",
        flush=True,
    )

    (cache_dir / "train_real.json").write_text(json.dumps(kept_real))
    (cache_dir / "train_synth.json").write_text(json.dumps(synth_recs))
    (cache_dir / "val_labeled.json").write_text(json.dumps(val_labeled))
    (cache_dir / "cal_crops.json").write_text(json.dumps(cal_raw))


# ==============================================================================
# Stage 1 + Stage 2: Multi-Scale Rectangular YOLOv8n-47 Training + QAT + Export
# ==============================================================================
class PlateCharDataset(Dataset):
    def __init__(
        self,
        real_items: list[dict],
        synth_items: list[dict],
        data_dir: Path,
        cache_dir: Path,
        canvas_hw: tuple[int, int],
        strong: bool = True,
        seed: int = 17,
    ):
        self.data_dir = data_dir
        self.cache_dir = cache_dir
        self.canvas_h, self.canvas_w = canvas_hw
        self.strong = strong
        self.base_seed = seed
        self.epoch = 0

        # Build balanced epoch index list: real LH+CMU x6, VRP x1, Synth x1, Hard-neg x1
        pool = []
        for r in real_items:
            p = data_dir / r["rel_path"]
            entry = (p, r["boxes"], r["source"], r["is_negative"])
            if r["source"] in ("lh_clean", "cmu_train"):
                pool.extend([entry] * 6)
            else:
                pool.append(entry)
        for r in synth_items:
            pool.append((cache_dir / r["rel_path"], r["boxes"], "synth", False))
        self.pool = pool

    def set_epoch(self, ep: int, canvas_hw: tuple[int, int], strong: bool) -> None:
        self.epoch = ep
        self.canvas_h, self.canvas_w = canvas_hw
        self.strong = strong

    def __len__(self) -> int:
        return len(self.pool)

    def __getitem__(self, idx: int):
        rng = np.random.default_rng(self.base_seed + self.epoch * 100003 + idx * 31 + os.getpid())
        path, raw_boxes, src, is_neg = self.pool[idx]
        with Image.open(path) as im:
            rgb = im.convert("RGB")
            if src != "synth":
                rgb = upscale_plate_crop(rgb)
            arr = np.asarray(rgb, dtype=np.uint8)

        ch, cw = self.canvas_h, self.canvas_w
        ih, iw = arr.shape[:2]

        # Letterbox into (ch, cw) with optional scale/position jitter (NEVER horizontal flip!)
        base_scale = min(float(ch) / float(ih), float(cw) / float(iw))
        if self.strong:
            sc_jit = float(rng.uniform(0.76, 1.04))
            ar_jit = float(rng.uniform(0.90, 1.12))
        else:
            sc_jit = float(rng.uniform(0.92, 1.02))
            ar_jit = float(rng.uniform(0.96, 1.04))
        rw = max(16, min(cw, int(round(iw * base_scale * sc_jit * ar_jit))))
        rh = max(16, min(ch, int(round(ih * base_scale * sc_jit))))
        max_l = max(0, cw - rw)
        max_t = max(0, ch - rh)
        if self.strong and (max_l > 0 or max_t > 0):
            left = int(rng.integers(0, max_l + 1)) if max_l > 0 else 0
            top = int(rng.integers(0, max_t + 1)) if max_t > 0 else 0
        else:
            left = max_l // 2
            top = max_t // 2

        resized = cv2.resize(arr, (rw, rh), interpolation=cv2.INTER_LINEAR)
        canvas = np.full((ch, cw, 3), 114, dtype=np.uint8)
        canvas[top : top + rh, left : left + rw] = resized

        boxes = []
        for row in raw_boxes:
            cid, cx, cy, bw, bh = row
            ncx = (left + cx * rw) / float(cw)
            ncy = (top + cy * rh) / float(ch)
            nbw = bw * rw / float(cw)
            nbh = bh * rh / float(ch)
            boxes.append([cid, ncx, ncy, nbw, nbh])
        boxes_np = np.array(boxes, dtype=np.float32).reshape(-1, 5)

        # Mild rotation (±7 deg) — safe for Thai characters!
        if self.strong and rng.random() < 0.50:
            angle = float(rng.uniform(-7.0, 7.0))
            M = cv2.getRotationMatrix2D((cw / 2.0, ch / 2.0), angle, 1.0)
            canvas = cv2.warpAffine(canvas, M, (cw, ch), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(114, 114, 114))
            if len(boxes_np):
                nb = []
                for cid, cx, cy, bw, bh in boxes_np:
                    x1, y1 = (cx - bw / 2) * cw, (cy - bh / 2) * ch
                    x2, y2 = (cx + bw / 2) * cw, (cy + bh / 2) * ch
                    corners = np.array([[x1, y1, 1], [x2, y1, 1], [x2, y2, 1], [x1, y2, 1]], dtype=np.float32)
                    tc = corners @ M.T
                    nx1, ny1 = float(np.clip(tc[:, 0].min(), 0, cw)), float(np.clip(tc[:, 1].min(), 0, ch))
                    nx2, ny2 = float(np.clip(tc[:, 0].max(), 0, cw)), float(np.clip(tc[:, 1].max(), 0, ch))
                    if nx2 - nx1 >= 4 and ny2 - ny1 >= 6:
                        nb.append([cid, (nx1 + nx2) / (2 * cw), (ny1 + ny2) / (2 * ch), (nx2 - nx1) / cw, (ny2 - ny1) / ch])
                boxes_np = np.array(nb, dtype=np.float32).reshape(-1, 5)

        # Photometric jitter
        img_f = canvas.astype(np.float32)
        if rng.random() < 0.75:
            alpha = float(rng.uniform(0.75, 1.28) if self.strong else rng.uniform(0.90, 1.10))
            beta = float(rng.uniform(-22.0, 22.0) if self.strong else rng.uniform(-8.0, 8.0))
            img_f = np.clip(img_f * alpha + beta, 0.0, 255.0)
        if self.strong and rng.random() < 0.45:
            hsv = cv2.cvtColor(img_f.astype(np.uint8), cv2.COLOR_RGB2HSV).astype(np.float32)
            hsv[:, :, 0] = (hsv[:, :, 0] + rng.uniform(-6.0, 6.0)) % 180.0
            hsv[:, :, 1] = np.clip(hsv[:, :, 1] * rng.uniform(0.65, 1.35), 0.0, 255.0)
            hsv[:, :, 2] = np.clip(hsv[:, :, 2] * rng.uniform(0.78, 1.22), 0.0, 255.0)
            img_f = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB).astype(np.float32)
        if self.strong and rng.random() < 0.18:
            img_f = cv2.GaussianBlur(img_f, (3, 3), 0.0)

        t = torch.from_numpy(np.ascontiguousarray(img_f.transpose(2, 0, 1), dtype=np.float32)) / 255.0
        return t, boxes_np


def collate_chars(batch):
    imgs = torch.stack([b[0] for b in batch], dim=0)
    b_idx, b_box, b_cls = [], [], []
    for i, (_, bx) in enumerate(batch):
        for row in bx:
            b_idx.append(i)
            b_cls.append([row[0]])
            b_box.append(row[1:])
    if b_box:
        tgt = {
            "batch_idx": torch.tensor(b_idx, dtype=torch.long),
            "bboxes": torch.tensor(np.array(b_box, dtype=np.float32), dtype=torch.float32),
            "cls": torch.tensor(np.array(b_cls, dtype=np.float32), dtype=torch.float32),
        }
    else:
        tgt = {
            "batch_idx": torch.zeros((0,), dtype=torch.long),
            "bboxes": torch.zeros((0, 4), dtype=torch.float32),
            "cls": torch.zeros((0, 1), dtype=torch.float32),
        }
    return imgs, tgt


def fake_quant_weight_per_channel_sym(w: torch.Tensor) -> torch.Tensor:
    max_abs = w.detach().abs().amax(dim=(1, 2, 3), keepdim=True).clamp_min(1e-8)
    scale = max_abs / 127.0
    q = torch.clamp(torch.round(w / scale), -127.0, 127.0)
    return w + (q * scale - w).detach()


class QATConv2d(nn.Module):
    def __init__(self, conv: nn.Conv2d):
        super().__init__()
        self.conv = conv
        self.register_buffer("act_min", torch.tensor(0.0, dtype=torch.float32))
        self.register_buffer("act_max", torch.tensor(1.0, dtype=torch.float32))
        self.register_buffer("initialized", torch.tensor(0, dtype=torch.int64))
        self.ema_momentum = 0.05

    def _fake_quant_act(self, x: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            cmin, cmax = x.detach().min(), x.detach().max()
            if int(self.initialized.item()) == 0:
                self.act_min.copy_(cmin)
                self.act_max.copy_(cmax)
                self.initialized.fill_(1)
            else:
                self.act_min.mul_(1.0 - self.ema_momentum).add_(cmin * self.ema_momentum)
                self.act_max.mul_(1.0 - self.ema_momentum).add_(cmax * self.ema_momentum)
        mn = torch.minimum(self.act_min, torch.zeros_like(self.act_min))
        mx = torch.maximum(self.act_max, torch.zeros_like(self.act_max))
        scale = ((mx - mn) / 255.0).clamp_min(1e-8)
        zp = torch.clamp(torch.round(-128.0 - mn / scale), -128.0, 127.0)
        q = torch.clamp(torch.round(x / scale + zp), -128.0, 127.0)
        return x + ((q - zp) * scale - x).detach()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.conv2d(
            self._fake_quant_act(x),
            fake_quant_weight_per_channel_sym(self.conv.weight),
            self.conv.bias,
            self.conv.stride,
            self.conv.padding,
            self.conv.dilation,
            self.conv.groups,
        )


def wrap_convs_for_qat(module: nn.Module, prefix: str = "") -> int:
    wrapped = 0
    for name, child in list(module.named_children()):
        full = f"{prefix}.{name}" if prefix else name
        if "dfl" in full or ("cv3" in full and full.endswith(".2")):
            continue
        if isinstance(child, nn.Conv2d):
            setattr(module, name, QATConv2d(child))
            wrapped += 1
        else:
            wrapped += wrap_convs_for_qat(child, full)
    return wrapped


def unwrap_qat_convs(module: nn.Module) -> int:
    n = 0
    for name, child in list(module.named_children()):
        if isinstance(child, QATConv2d):
            setattr(module, name, child.conv)
            n += 1
        else:
            n += unwrap_qat_convs(child)
    return n


class ModelEMA:
    def __init__(self, model: nn.Module, decay: float = 0.994):
        self.ema = copy.deepcopy(model).eval()
        for p in self.ema.parameters():
            p.requires_grad_(False)
        self.decay = decay
        self.updates = 0

    @torch.no_grad()
    def update(self, model: nn.Module):
        self.updates += 1
        d = self.decay * (1.0 - math.exp(-self.updates / 300.0))
        msd = model.state_dict()
        for k, v in self.ema.state_dict().items():
            if v.dtype.is_floating_point:
                v.mul_(d).add_(msd[k].detach(), alpha=1.0 - d)
            else:
                v.copy_(msd[k])


def build_yolo8n_47(base_pt: Path) -> nn.Module:
    """Build YOLOv8n with 47 classes and transfer COCO backbone+neck+box head weights."""
    from ultralytics.nn.tasks import DetectionModel
    y_base = YOLO(str(base_pt))
    base_sd = y_base.model.state_dict()
    model = DetectionModel(cfg="yolov8n.yaml", ch=3, nc=47, verbose=False).float()
    own_sd = model.state_dict()
    matched = {k: v for k, v in base_sd.items() if k in own_sd and own_sd[k].shape == v.shape}
    model.load_state_dict(matched, strict=False)
    model.names = {i: CLASS_LABELS[i] for i in range(47)}
    model.args = get_cfg()
    model.args.box = 7.5
    model.args.cls = 1.0
    model.args.dfl = 1.5
    print(f"  Built YOLOv8n-47: transferred {len(matched)}/{len(own_sd)} weight tensors from {base_pt.name}", flush=True)
    return model


@torch.no_grad()
def eval_val_torch(model: nn.Module, val_items: list[dict], data_dir: Path, size: int, device: torch.device) -> dict:
    m = copy.deepcopy(model).eval()
    m.model[-1].export = True
    m.model[-1].dynamic = True
    ref_read = pred_read = exact = dig_eq = raw_eq = neg_fp = neg_tot = 0
    for it in val_items:
        im = Image.open(data_dir / it["rel_path"]).convert("RGB")
        ups = upscale_plate_crop(im)
        arr = np.asarray(ups, dtype=np.uint8)
        tensor, (iw, ih, _, _, _, _, _) = preprocess_rect_yolo(arr, size)
        x = torch.from_numpy(tensor).to(device)
        out = m(x)
        if isinstance(out, (tuple, list)):
            out = out[0]
        dets = decode_plate_chars(out.cpu().numpy(), tensor.shape, iw, ih, conf_thr=0.30, iou_thr=0.70, class_agnostic=False)
        p_norm, p_raw = chars_to_reading(dets)
        if it["is_negative"]:
            neg_tot += 1
            if dets:
                neg_fp += 1
            continue
        t_norm = it["teacher_norm"]
        t_raw = it["teacher_raw"]
        if p_norm is not None:
            pred_read += 1
        if t_norm is not None:
            ref_read += 1
            if p_norm == t_norm:
                exact += 1
            if digits_only(p_norm) == digits_only(t_norm) and digits_only(t_norm):
                dig_eq += 1
        if p_raw == t_raw and t_raw:
            raw_eq += 1
    return {
        "size": size,
        "ref_read": ref_read,
        "pred_read": pred_read,
        "exact": exact,
        "exact_rate": round(exact / max(1, ref_read), 4),
        "dig_eq": dig_eq,
        "dig_rate": round(dig_eq / max(1, ref_read), 4),
        "raw_eq": raw_eq,
        "neg_fp": neg_fp,
        "neg_tot": neg_tot,
    }


def eval_val_onnx(onnx_path: Path, val_items: list[dict], data_dir: Path, size: int) -> dict:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    s = ort.InferenceSession(str(onnx_path), opts, providers=["CPUExecutionProvider"])
    ref_read = pred_read = exact = dig_eq = neg_fp = neg_tot = 0
    for it in val_items:
        im = Image.open(data_dir / it["rel_path"]).convert("RGB")
        ups = upscale_plate_crop(im)
        arr = np.asarray(ups, dtype=np.uint8)
        tensor, (iw, ih, _, _, _, _, _) = preprocess_rect_yolo(arr, size)
        out = s.run(["output0"], {"images": tensor})[0]
        dets = decode_plate_chars(out, tensor.shape, iw, ih, conf_thr=0.30, iou_thr=0.70, class_agnostic=False)
        p_norm, _ = chars_to_reading(dets)
        if it["is_negative"]:
            neg_tot += 1
            if dets:
                neg_fp += 1
            continue
        t_norm = it["teacher_norm"]
        if p_norm is not None:
            pred_read += 1
        if t_norm is not None:
            ref_read += 1
            if p_norm == t_norm:
                exact += 1
            if digits_only(p_norm) == digits_only(t_norm) and digits_only(t_norm):
                dig_eq += 1
    return {
        "size": size,
        "ref_read": ref_read,
        "pred_read": pred_read,
        "exact": exact,
        "exact_rate": round(exact / max(1, ref_read), 4),
        "dig_eq": dig_eq,
        "dig_rate": round(dig_eq / max(1, ref_read), 4),
        "neg_fp": neg_fp,
        "neg_tot": neg_tot,
    }


def export_dynamic_and_quantize(
    net_cpu: nn.Module,
    out_dir: Path,
    stem: str,
    cal_items: list[dict],
    val_items: list[dict],
    data_dir: Path,
    cal_size: int,
) -> dict:
    net_cpu = copy.deepcopy(net_cpu).cpu().float().eval()
    net_cpu.model[-1].export = True
    net_cpu.model[-1].dynamic = True

    class Wrapper(nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, images):
            out = self.m(images)
            return out[0] if isinstance(out, (tuple, list)) else out

    wrapper = Wrapper(net_cpu).eval()
    dummy = torch.full((1, 3, 256, 384), 0.5, dtype=torch.float32)
    fp32_path = out_dir / f"{stem}_fp32.onnx"
    torch.onnx.export(
        wrapper,
        dummy,
        str(fp32_path),
        opset_version=17,
        dynamo=False,
        input_names=["images"],
        output_names=["output0"],
        dynamic_axes={
            "images": {0: "batch", 2: "height", 3: "width"},
            "output0": {0: "batch", 2: "anchors"},
        },
    )
    proto = onnx.load(str(fp32_path))
    meta = proto.metadata_props.add()
    meta.key = "names"
    meta.value = str({i: CLASS_LABELS[i] for i in range(47)})
    onnx.save(proto, str(fp32_path))

    # Verify dynamic H/W parity across 3 distinct shapes!
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(fp32_path), opts, providers=["CPUExecutionProvider"])
    for h_t, w_t in [(256, 384), (288, 480), (384, 640)]:
        xt = np.random.default_rng(17).random((1, 3, h_t, w_t), dtype=np.float32)
        exp_a = sum((h_t // s) * (w_t // s) for s in (8, 16, 32))
        ort_o = sess.run(["output0"], {"images": xt})[0]
        with torch.no_grad():
            pt_o = wrapper(torch.from_numpy(xt)).numpy()
        assert ort_o.shape == (1, 51, exp_a) and np.isfinite(ort_o).all(), f"Shape mismatch: {ort_o.shape} vs {(1,51,exp_a)}"
        diff = float(np.max(np.abs(ort_o - pt_o)))
        assert diff < 1e-2, f"Parity diff too large at {h_t}x{w_t}: {diff}"

    # Exclude ONLY DFL conv AND the 3 tiny final cv3.*.2 (1x1 -> 47ch) classification output convs from INT8!
    exclude = []
    for n in proto.graph.node:
        if n.op_type != "Conv":
            continue
        if "dfl" in n.name.lower() or re.search(r"cv3\.\d+/cv3\.\d+\.2/Conv$", n.name):
            exclude.append(n.name)
        elif "cv3" in n.name.lower():
            w_name = n.input[1]
            for init in proto.graph.initializer:
                if init.name == w_name and len(init.dims) == 4 and init.dims[0] == 47:
                    if n.name not in exclude:
                        exclude.append(n.name)
    exclude = sorted(set(exclude))
    print(f"  [{stem}] Dynamic ONNX verified! Excluding {len(exclude)} head convs from INT8: {exclude}", flush=True)

    prep_path = out_dir / f"{stem}_prep.onnx"
    quant_pre_process(str(fp32_path), str(prep_path), skip_optimization=True, skip_symbolic_shape=True)

    class CalReader(CalibrationDataReader):
        def __init__(self, items, sz, fixed_square: bool = False):
            self.items = items
            self.sz = sz
            self.fixed_square = fixed_square
            self.i = 0

        def get_next(self):
            if self.i >= len(self.items):
                return None
            it = self.items[self.i]
            self.i += 1
            im = Image.open(data_dir / it["rel_path"]).convert("RGB")
            arr = np.asarray(upscale_plate_crop(im), dtype=np.uint8)
            if self.fixed_square:
                ih, iw = arr.shape[:2]
                scale = min(float(self.sz) / float(ih), float(self.sz) / float(iw))
                rw = max(1, int(round(float(iw) * scale)))
                rh = max(1, int(round(float(ih) * scale)))
                resized = cv2.resize(arr, (rw, rh), interpolation=cv2.INTER_LINEAR)
                canvas = np.full((self.sz, self.sz, 3), 114, dtype=np.uint8)
                top = (self.sz - rh) // 2
                left = (self.sz - rw) // 2
                canvas[top : top + rh, left : left + rw] = resized
                tensor = np.ascontiguousarray(canvas.transpose(2, 0, 1)[None], dtype=np.float32) / np.float32(255.0)
            else:
                tensor, _ = preprocess_rect_yolo(arr, self.sz)
            return {"images": tensor}

    res = {
        "fp32": {
            "path": fp32_path.name,
            "sha256": sha256_file(fp32_path),
            "bytes": fp32_path.stat().st_size,
            "val_384": eval_val_onnx(fp32_path, val_items, data_dir, 384),
            "val_480": eval_val_onnx(fp32_path, val_items, data_dir, 480),
            "val_640": eval_val_onnx(fp32_path, val_items, data_dir, 640),
        }
    }
    for tag, method, extra in [
        ("minmax", CalibrationMethod.MinMax, {"ActivationSymmetric": False, "WeightSymmetric": True}),
        ("pct9999", CalibrationMethod.Percentile, {"ActivationSymmetric": False, "WeightSymmetric": True, "CalibPercentile": 99.99}),
    ]:
        qpath = out_dir / f"{stem}_{tag}_int8.onnx"
        quantize_static(
            model_input=str(prep_path),
            model_output=str(qpath),
            calibration_data_reader=CalReader(
                cal_items[:128] if tag == "pct9999" else cal_items,
                cal_size,
                fixed_square=(tag == "pct9999"),
            ),
            quant_format=QuantFormat.QDQ,
            op_types_to_quantize=["Conv"],
            per_channel=True,
            weight_type=QuantType.QInt8,
            activation_type=QuantType.QInt8,
            calibrate_method=method,
            nodes_to_exclude=exclude,
            extra_options=extra,
        )
        res[f"{tag}_int8"] = {
            "path": qpath.name,
            "sha256": sha256_file(qpath),
            "bytes": qpath.stat().st_size,
            "val_384": eval_val_onnx(qpath, val_items, data_dir, 384),
            "val_480": eval_val_onnx(qpath, val_items, data_dir, 480),
            "val_640": eval_val_onnx(qpath, val_items, data_dir, 640),
        }
    if prep_path.exists():
        prep_path.unlink()
    return res


def train_model(args) -> None:
    t0 = time.time()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    tag = args.name
    print(f"[{tag}] Starting training on {device}, eval_size={args.eval_size}, bs={args.batch_size}", flush=True)

    real_items = json.loads((args.cache_dir / "train_real.json").read_text())
    synth_items = json.loads((args.cache_dir / "train_synth.json").read_text())
    val_items = json.loads((args.cache_dir / "val_labeled.json").read_text())
    cal_items = json.loads((args.cache_dir / "cal_crops.json").read_text())

    model = build_yolo8n_47(args.data_dir / "yolov8n.pt").to(device)
    model.requires_grad_(True)
    model.model[-1].dfl.requires_grad_(False)
    ema = ModelEMA(model, decay=0.994)

    if args.eval_size == 384:
        ms_shapes = [(224, 384), (256, 384), (288, 384), (256, 416), (288, 480)]
        default_hw = (256, 384)
    else:
        ms_shapes = [(256, 384), (288, 480), (320, 480), (352, 512), (352, 640)]
        default_hw = (320, 480)

    ds = PlateCharDataset(real_items, synth_items, args.data_dir, args.cache_dir, default_hw, strong=True, seed=args.seed)
    dl = DataLoader(
        ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers,
        collate_fn=collate_chars, pin_memory=True, persistent_workers=True, prefetch_factor=4, drop_last=True
    )

    bb_p, head_p = [], []
    for i, m in enumerate(model.model):
        if i <= 9:
            bb_p.extend(m.parameters())
        else:
            head_p.extend([p for p in m.parameters() if p.requires_grad])

    opt = torch.optim.AdamW([
        {"params": bb_p, "lr": 8.0e-4, "weight_decay": 5e-4},
        {"params": head_p, "lr": 2.0e-3, "weight_decay": 5e-4},
    ])

    def lr_lambda(ep):
        if ep < 3:
            return (ep + 1) / 3.0
        prog = (ep - 3) / max(1, args.epochs - 3)
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    best_sc = -1.0
    best_sd = None
    shape_rng = random.Random(args.seed)

    for ep in range(args.epochs):
        hw = default_hw if ep >= args.epochs - 6 else shape_rng.choice(ms_shapes)
        ds.set_epoch(ep, hw, strong=(ep < args.epochs - 5))
        model.train()
        losses = []
        for xb, tgt in dl:
            xb = xb.to(device, non_blocking=True)
            tgt = {k: v.to(device, non_blocking=True) for k, v in tgt.items()}
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                preds = model(xb)
                loss = model.loss(tgt, preds)[0].sum() / xb.shape[0]
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            opt.step()
            ema.update(model)
            losses.append(float(loss.item()))
        sched.step()
        if ep == 0 and device.type == "cuda":
            smi = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total", "--format=csv,noheader"],
                text=True
            ).strip()
            print(f"[{tag}] Epoch 1 GPU: {smi}", flush=True)
        if (ep + 1) in (1, 10, 20, 30, 35, 40, args.epochs) or (ep + 1) >= args.epochs - 6:
            ev = eval_val_torch(ema.ema, val_items, args.data_dir, args.eval_size, device)
            sc = ev["exact_rate"] + 0.25 * ev["dig_rate"] - 0.02 * ev["neg_fp"]
            if sc >= best_sc:
                best_sc = sc
                best_sd = copy.deepcopy(ema.ema.state_dict())
            print(f"[{tag}] P1 ep {ep+1:02d}/{args.epochs} hw={hw} loss={np.mean(losses):.4f} val@{args.eval_size}={ev} best={best_sc:.4f}", flush=True)

    net_best = copy.deepcopy(ema.ema).cpu().float()
    if best_sd is not None:
        net_best.load_state_dict(best_sd)
    torch.save(net_best.state_dict(), args.out_dir / f"{tag}_preqat_best.pt")

    # Stage 2: Fused-Conv QAT (excluding DFL + final 47-class head convs!)
    qat_net = copy.deepcopy(net_best).cpu().float()
    qat_net.fuse()
    n_w = wrap_convs_for_qat(qat_net)
    print(f"[{tag}] Stage 2 QAT: wrapped {n_w} fused Conv2d layers", flush=True)
    qat_net.to(device)
    qat_net.requires_grad_(True)
    qat_net.model[-1].dfl.requires_grad_(False)
    qat_ema = ModelEMA(qat_net, decay=0.985)
    qopt = torch.optim.AdamW([p for p in qat_net.parameters() if p.requires_grad], lr=1.5e-4, weight_decay=2e-4)
    qsched = torch.optim.lr_scheduler.CosineAnnealingLR(qopt, T_max=args.qat_epochs, eta_min=1e-5)

    best_qsc = -1.0
    best_qsd = None
    for ep in range(args.qat_epochs):
        ds.set_epoch(1000 + ep, default_hw, strong=(ep < args.qat_epochs - 3))
        qat_net.train()
        losses = []
        for xb, tgt in dl:
            xb = xb.to(device, non_blocking=True)
            tgt = {k: v.to(device, non_blocking=True) for k, v in tgt.items()}
            qopt.zero_grad(set_to_none=True)
            preds = qat_net(xb)
            loss = qat_net.loss(tgt, preds)[0].sum() / xb.shape[0]
            loss.backward()
            torch.nn.utils.clip_grad_norm_(qat_net.parameters(), 10.0)
            qopt.step()
            qat_ema.update(qat_net)
            losses.append(float(loss.item()))
        qsched.step()
        ev = eval_val_torch(qat_ema.ema, val_items, args.data_dir, args.eval_size, device)
        sc = ev["exact_rate"] + 0.25 * ev["dig_rate"] - 0.02 * ev["neg_fp"]
        if sc >= best_qsc:
            best_qsc = sc
            best_qsd = copy.deepcopy(qat_ema.ema.state_dict())
        if (ep + 1) in (1, 4, 8, args.qat_epochs) or sc >= best_qsc:
            print(f"[{tag}] QAT ep {ep+1:02d}/{args.qat_epochs} loss={np.mean(losses):.4f} val@{args.eval_size}={ev}", flush=True)

    best_qat_model = copy.deepcopy(qat_ema.ema).cpu().float()
    if best_qsd is not None:
        best_qat_model.load_state_dict(best_qsd)
    unwrap_qat_convs(best_qat_model)
    res_best = export_dynamic_and_quantize(best_qat_model, args.out_dir, f"{tag}_qat", cal_items, val_items, args.data_dir, args.eval_size)

    summary = {
        "tag": tag,
        "eval_size": args.eval_size,
        "elapsed_s": round(time.time() - t0, 1),
        "best_qat": res_best,
    }
    (args.out_dir / f"{tag}_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"[{tag}] DONE in {summary['elapsed_s']}s! {json.dumps(res_best)}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["prepare", "train"], required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=Path("runs/yolo_chars"))
    parser.add_argument("--name", type=str, default="char_yolo8n_ms384")
    parser.add_argument("--eval-size", type=int, default=384)
    parser.add_argument("--epochs", type=int, default=45)
    parser.add_argument("--qat-epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=80)
    parser.add_argument("--num-workers", type=int, default=3)
    parser.add_argument("--n-synth", type=int, default=4500)
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args()

    if args.mode == "prepare":
        prepare_dataset(args.data_dir, args.cache_dir, n_synth=args.n_synth)
    else:
        train_model(args)


if __name__ == "__main__":
    main()

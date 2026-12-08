#!/usr/bin/env python3
"""
CAD vs Real part-presence checker  (VizExperts AI Developer Intern - Problem Statement 1)

Given
  * a real photo of a physical assembly,
  * a render of its CAD model from (roughly) the same viewpoint,
  * a label mask of that render (each part painted with its own pixel value),
  * a JSON that maps part names -> pixel values,
it decides, for every part in the JSON, whether that part is PRESENT or ABSENT in
the real photo, and draws the result on both the CAD image and the real image.

Pipeline
  1. Load + normalise inputs (mask may be grayscale, RGB or palettised BMP;
     labels may sit in one colour channel; several JSON layouts supported).
  2. Align the real photo to the CAD frame with a homography. Candidates
     (identity, SIFT, ECC on edge maps) are compared and the one whose edges
     best overlap the CAD edges is kept.
  3. For every part, measure image edges that run ACROSS the CAD outline, in a
     thin band on the outline and in a band just inside it:
        contrast = edge strength on the outline / typical edge strength of the scene
        on/inside = edge strength on the outline / edge strength just inside
     A real part has a clear edge right on its outline. A missing part leaves
     either nothing (flat surface -> low contrast) or a smaller feature such as
     the empty hole a bolt went into (edges INSIDE the outline -> low on/inside).
  4. (Optional, recommended) With a known-good reference photo, each part is
     also compared to the same part in the reference. A part that looks present
     but differs from the reference is reported CHANGED (moved, damaged,
     covered, wrong part) - the bridge to Problem Statement 2.
  5. Draw overlays (green present, red absent, orange changed, grey not
     visible) and write a JSON report.

Usage
  python inspect_parts.py --folder path/to/TestCase2
  python inspect_parts.py --real BG.png --cad FG.png --mask Mask.bmp --json 0000.json
  python inspect_parts.py --folder data --real data/BG_00_TestImage*.png --reference data/BG_00.png
"""
import argparse
import glob
import io
import json
import os
import sys

import cv2
import numpy as np
from PIL import Image

GREEN = (60, 200, 60)
RED = (40, 40, 230)
ORANGE = (0, 150, 255)
GREY = (160, 160, 160)
ALIGN_MAX_SIDE = 1600          # alignment runs on a downscaled copy for speed


# --------------------------------------------------------------------------- #
# 1. Loading
# --------------------------------------------------------------------------- #
def _norm_value(v):
    """Turn whatever the JSON uses for a pixel value into int or (R,G,B)."""
    if isinstance(v, bool):
        raise ValueError(v)
    if isinstance(v, (int, float)):
        return int(v)
    if isinstance(v, (list, tuple)):
        if len(v) == 1:
            return _norm_value(v[0])
        if len(v) in (3, 4):
            return tuple(int(x) for x in v[:3])
    if isinstance(v, str):
        s = v.strip()
        if s.startswith("#") and len(s) == 7:
            return tuple(int(s[i:i + 2], 16) for i in (1, 3, 5))
        if "," in s:
            return _norm_value([float(x) for x in s.strip("()[]").split(",")])
        return int(float(s))
    if isinstance(v, dict):
        for k in ("StencilValue", "stencilValue", "stencil_value", "stencil", "pixel",
                  "pixel_value", "pixelValue", "value", "id", "label", "color", "colour", "rgb"):
            if k in v:
                return _norm_value(v[k])
    raise ValueError(f"cannot interpret pixel value {v!r}")


def load_part_map(path):
    """Return {part_name: value} from a JSON file (path or file-like object)."""
    if hasattr(path, "read"):
        raw = path.read()
        return parse_part_map(json.loads(raw.decode("utf-8") if isinstance(raw, bytes) else raw))
    with open(path, encoding="utf-8") as f:
        return parse_part_map(json.load(f))


def parse_part_map(data):
    """Return {part_name: value}. Handles the common JSON layouts."""
    # {"parts": {...}} / {"PartNamesToPixelMap": [...]} style wrappers
    if isinstance(data, dict) and len(data) == 1 and isinstance(
            next(iter(data.values())), (dict, list)):
        inner = next(iter(data.values()))
        if not (isinstance(inner, list) and len(inner) in (3, 4)
                and all(isinstance(x, (int, float)) for x in inner)):
            data = inner

    parts = {}
    if isinstance(data, dict):
        keys_numeric = all(str(k).strip().lstrip("-").isdigit() for k in data)
        vals_text = all(isinstance(v, str) and not v.strip().lstrip("-").isdigit()
                        for v in data.values())
        if keys_numeric and vals_text:          # {"10": "Bolt"} -> invert
            data = {v: int(k) for k, v in data.items()}
        for name, v in data.items():
            parts[str(name)] = _norm_value(v)
    elif isinstance(data, list):                # [{"name":..,"pixel":..}, ...]
        for i, item in enumerate(data):
            if not isinstance(item, dict):
                raise ValueError("unsupported JSON list layout")
            name_keys = ("Name", "name", "part", "partName", "part_name", "PartName")
            name = next((item[k] for k in name_keys if k in item), f"part_{i}")
            rest = {k: v for k, v in item.items() if k not in name_keys}
            parts[str(name)] = _norm_value(rest if len(rest) != 1 else next(iter(rest.values())))
    else:
        raise ValueError("unsupported JSON layout")
    return parts


def load_mask(path):
    """Return the mask as either a 2-D label array or an HxWx3 RGB array.
    Accepts a path or a file-like object."""
    raw = path.read() if hasattr(path, "read") else None
    src = io.BytesIO(raw) if raw is not None else path
    im = Image.open(src)                                # reads the header only
    if im.mode in ("P", "L", "1"):                      # palette index / grey = label
        return np.array(im)
    if im.mode in ("I", "I;16"):
        return np.array(im).astype(np.int32)
    # colour mask: OpenCV decodes big images with far less temporary memory than Pillow
    arr = (cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_UNCHANGED) if raw is not None
           else cv2.imread(path, cv2.IMREAD_UNCHANGED))
    if arr is None:
        arr = np.array(im.convert("RGB"))
    else:
        if arr.ndim == 2:
            return arr
        arr = np.ascontiguousarray(arr[..., 2::-1])     # BGR(A) -> RGB
    if np.array_equal(arr[..., 0], arr[..., 1]) and np.array_equal(arr[..., 1], arr[..., 2]):
        return np.ascontiguousarray(arr[..., 0])
    return arr


def part_masks(mask, part_map):
    """Return {name: bool mask} plus a note about how the mask was decoded."""
    out = {}
    if mask.ndim == 2:
        note = "single-channel labels"
        for name, v in part_map.items():
            if isinstance(v, tuple):          # RGB given but grey mask: use luma
                v = int(round(0.299 * v[0] + 0.587 * v[1] + 0.114 * v[2]))
            out[name] = mask == v
        return out, note

    int_vals = [v for v in part_map.values() if isinstance(v, int)]
    best_ch, best_hits = 0, -1
    if int_vals:                              # labels hidden in one channel?
        for ch in range(3):
            u = set(np.unique(mask[..., ch]).tolist())
            hits = sum(v in u for v in int_vals)
            if hits > best_hits:
                best_ch, best_hits = ch, hits
    note = f"RGB mask, integer labels read from {'RGB'[best_ch]} channel"
    for name, v in part_map.items():
        if isinstance(v, tuple):
            out[name] = np.all(mask == np.array(v)[None, None, :], axis=-1)
            note = "RGB mask, colour labels"
        else:
            out[name] = mask[..., best_ch] == v
    return out, note


def read_bgr(path):
    """Read a colour image from a path or a file-like object / bytes."""
    if hasattr(path, "read") or isinstance(path, (bytes, bytearray)):
        raw = path.read() if hasattr(path, "read") else path
        img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            import io
            img = cv2.cvtColor(np.array(Image.open(io.BytesIO(raw)).convert("RGB")), cv2.COLOR_RGB2BGR)
        return img
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:                           # fall back to Pillow (odd formats)
        img = cv2.cvtColor(np.array(Image.open(path).convert("RGB")), cv2.COLOR_RGB2BGR)
    return img


def clean_region(region, min_frac=0.05, min_px=20):
    """Drop stray anti-aliasing specks: keep blobs >= 5% of the part's biggest blob."""
    n, lab, st, _ = cv2.connectedComponentsWithStats(region.astype(np.uint8), connectivity=8)
    if n <= 2:
        return region
    big = st[1:, cv2.CC_STAT_AREA].max()
    keep = [i for i in range(1, n) if st[i, cv2.CC_STAT_AREA] >= max(min_frac * big, min_px)]
    return np.isin(lab, keep)


# --------------------------------------------------------------------------- #
# 2. Alignment (real photo -> CAD frame)
# --------------------------------------------------------------------------- #
def gradient_map(gray, sigma=1.5):
    g = cv2.GaussianBlur(gray.astype(np.float32), (0, 0), sigma)
    mag = cv2.magnitude(cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3),
                        cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3))
    return np.clip(mag / (np.percentile(mag, 99) + 1e-6), 0, 1)


def label_boundaries(labels):
    k = np.ones((3, 3), np.uint8)
    lab = labels.astype(np.float32)
    return (cv2.dilate(lab, k) != cv2.erode(lab, k)).astype(np.float32)


def edge_overlap_score(ref_edges, img_edges, roi):
    """Normalised cross-correlation of two (blurred) edge maps inside roi."""
    a = cv2.GaussianBlur(ref_edges, (0, 0), 3)[roi]
    b = cv2.GaussianBlur(img_edges, (0, 0), 3)[roi]
    a = a - a.mean()
    b = b - b.mean()
    return float((a * b).sum() / (np.sqrt((a * a).sum() * (b * b).sum()) + 1e-9))


def sane_homography(H, w, h):
    if H is None or not np.all(np.isfinite(H)):
        return False
    c = np.float32([[0, 0], [w, 0], [w, h], [0, h]]).reshape(-1, 1, 2)
    p = cv2.perspectiveTransform(c, H).reshape(-1, 2)
    area = cv2.contourArea(p.astype(np.float32))
    return cv2.isContourConvex(p.astype(np.float32)) and 0.2 < area / (w * h) < 5


def sift_homography(src_gray, dst_gray, dst_roi=None, min_inliers=12):
    """Homography mapping src pixels -> dst pixels, or None."""
    sift = cv2.SIFT_create(nfeatures=4000)
    clahe = cv2.createCLAHE(2.0, (8, 8))
    k1, d1 = sift.detectAndCompute(clahe.apply(src_gray), None)
    k2, d2 = sift.detectAndCompute(clahe.apply(dst_gray),
                                   None if dst_roi is None else dst_roi.astype(np.uint8) * 255)
    if d1 is None or d2 is None or len(k1) < 8 or len(k2) < 8:
        return None, 0
    matches = cv2.BFMatcher(cv2.NORM_L2).knnMatch(d1, d2, k=2)
    good = [m for m, n in (p for p in matches if len(p) == 2) if m.distance < 0.75 * n.distance]
    if len(good) < min_inliers:
        return None, len(good)
    src = np.float32([k1[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    dst = np.float32([k2[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
    H, inl = cv2.findHomography(src, dst, cv2.RANSAC, 4.0)
    n_in = int(inl.sum()) if inl is not None else 0
    return (H if n_in >= min_inliers else None), n_in


def ecc_homography(ref_edges, img_edges, roi, init=None, motion=cv2.MOTION_HOMOGRAPHY):
    """ECC on edge maps (polarity-free, so a render can be matched to a photo).
    Returns homography mapping img pixels -> ref pixels, or None."""
    W = np.eye(3, dtype=np.float32) if init is None else np.linalg.inv(init).astype(np.float32)
    crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 200, 1e-6)
    for s in (0.25, 0.5, 1.0):
        S = np.diag([s, s, 1]).astype(np.float32)
        t = cv2.resize(ref_edges, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        i = cv2.resize(img_edges, (t.shape[1], t.shape[0]), interpolation=cv2.INTER_AREA)
        m = cv2.resize(roi.astype(np.uint8), (t.shape[1], t.shape[0]),
                       interpolation=cv2.INTER_NEAREST)
        Ws = S @ W @ np.linalg.inv(S)
        try:
            if motion == cv2.MOTION_HOMOGRAPHY:
                _, Ws = cv2.findTransformECC(t, i, Ws.astype(np.float32), motion, crit, m, 5)
            else:
                _, w2 = cv2.findTransformECC(t, i, Ws[:2].astype(np.float32), motion, crit, m, 5)
                Ws = np.vstack([w2, [0, 0, 1]]).astype(np.float32)
        except cv2.error:
            return None
        W = np.linalg.inv(S) @ Ws @ S
    return np.linalg.inv(W)                  # ECC warp maps ref->img; invert


def align_to_cad(real_small, cad_gray, labels_any, fg):
    """Pick the best homography (real_small -> CAD frame). Returns (H, method, score).
    Works on a downscaled copy; the returned H is for full mask resolution."""
    h, w = cad_gray.shape
    s = min(1.0, ALIGN_MAX_SIDE / max(h, w))
    S = np.diag([s, s, 1.0])
    sz = (int(round(w * s)), int(round(h * s)))
    cad_s = cv2.resize(cad_gray, sz, interpolation=cv2.INTER_AREA)
    lab_s = cv2.resize(labels_any.astype(np.float32), sz, interpolation=cv2.INTER_NEAREST)
    fg_s = cv2.resize(fg.astype(np.uint8), sz, interpolation=cv2.INTER_NEAREST) > 0
    real_gray = cv2.cvtColor(cv2.resize(real_small, sz, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)

    ref_edges = np.maximum(gradient_map(cad_s), label_boundaries(lab_s))
    img_edges = gradient_map(real_gray)
    roi = cv2.dilate(fg_s.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0

    cands = {"identity": np.eye(3)}
    Hs, _ = sift_homography(real_gray, cad_s, roi)
    if sane_homography(Hs, *sz):
        cands["sift"] = Hs
    Ha = ecc_homography(ref_edges, img_edges, roi, motion=cv2.MOTION_AFFINE)
    if sane_homography(Ha, *sz):
        cands["ecc_affine"] = Ha
    for base in list(cands):
        if base == "identity":
            continue
        Hr = ecc_homography(ref_edges, img_edges, roi, init=cands[base])
        if sane_homography(Hr, *sz):
            cands[base + "+ecc_h"] = Hr

    best = None
    for name, H in cands.items():
        warped = cv2.warpPerspective(img_edges, H, sz)
        sc = edge_overlap_score(ref_edges, warped, roi)
        if best is None or sc > best[2]:
            best = (H, name, sc)
    H, name, sc = best
    return np.linalg.inv(S) @ H @ S, name, sc


def photo_to_photo(src_bgr, dst_bgr):
    """Homography src -> dst between two photos of the same scene (downscaled SIFT)."""
    h, w = dst_bgr.shape[:2]
    s = min(1.0, ALIGN_MAX_SIDE / max(h, w))
    S = np.diag([s, s, 1.0])
    sz = (int(round(w * s)), int(round(h * s)))
    g = lambda im: cv2.cvtColor(cv2.resize(im, sz, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    H, n_in = sift_homography(g(src_bgr), g(dst_bgr), min_inliers=25)
    if not sane_homography(H, *sz):
        return None
    return np.linalg.inv(S) @ H @ S


# --------------------------------------------------------------------------- #
# 3. Per-part presence test
# --------------------------------------------------------------------------- #
def outline_edge_bands(gx, gy, region, diag):
    """Edge strength ACROSS the CAD outline, in a band ON the outline and a band
    just INSIDE it (and just outside, used when the part is too thin for an
    inside band).

    The signed distance to the CAD outline gives, at every pixel, both which
    band it falls in and the outline's normal direction n. We average |g . n|,
    the image gradient component that crosses the outline, so random texture
    running in other directions counts for little.
    """
    ys, xs = np.nonzero(region)
    R = np.sqrt(region.sum() / np.pi)                      # equivalent radius
    w = float(np.clip(0.15 * R, 3, 0.012 * diag))          # band width
    m = int(4 * w) + 4
    H, W = region.shape
    x0, y0 = max(0, xs.min() - m), max(0, ys.min() - m)
    x1, y1 = min(W, xs.max() + m + 1), min(H, ys.max() + m + 1)
    ru = region[y0:y1, x0:x1].astype(np.uint8)
    sd = cv2.distanceTransform(1 - ru, cv2.DIST_L2, 5) - cv2.distanceTransform(ru, cv2.DIST_L2, 5)
    sds = cv2.GaussianBlur(sd, (0, 0), 2)
    nx, ny = cv2.Sobel(sds, cv2.CV_32F, 1, 0), cv2.Sobel(sds, cv2.CV_32F, 0, 1)
    nn = np.hypot(nx, ny) + 1e-6
    proj = np.abs(gx[y0:y1, x0:x1] * nx / nn + gy[y0:y1, x0:x1] * ny / nn)
    # outline band leans outward: parts that stick out toward the camera look bigger
    on = (sd >= -w) & (sd <= 1.5 * w)
    inside = (sd < -w) & (sd >= -3 * w)
    outside = (sd > 1.5 * w) & (sd <= 3.5 * w)
    mean = lambda b: float(proj[b].mean()) if b.sum() > 10 else None
    return mean(on), mean(inside), mean(outside)


def reference_similarity(test_grad, ref_grad, region, pad):
    """NCC of edge structure in/around the part between test and reference."""
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * pad + 1, 2 * pad + 1))
    roi = cv2.dilate(region.astype(np.uint8), k) > 0
    a = cv2.GaussianBlur(test_grad, (0, 0), 1.5)[roi]
    b = cv2.GaussianBlur(ref_grad, (0, 0), 1.5)[roi]
    a, b = a - a.mean(), b - b.mean()
    return float((a * b).sum() / (np.sqrt((a * a).sum() * (b * b).sum()) + 1e-9))


# --------------------------------------------------------------------------- #
# 4. Drawing
# --------------------------------------------------------------------------- #
def status_colour(status):
    return {"PRESENT": GREEN, "ABSENT": RED, "CHANGED": ORANGE}.get(status, GREY)


def short_name(name, n=26):
    return name if len(name) <= n else ".." + name[-(n - 2):]


def draw_parts(img, results, contour_sets, region_sets, alpha=0.35):
    """contour_sets: {name: list of Nx1x2 float contours in this image's frame}.
    region_sets:  {name: bool mask of the part's own pixels in this image's frame}."""
    out = img.copy()
    fill = img.copy()
    th = max(2, int(round(max(img.shape[:2]) / 500)))
    area = img.shape[0] * img.shape[1]
    for r in results:
        reg = region_sets.get(r["name"])
        if reg is not None and reg.sum() < 0.04 * area:    # big parts: outline only
            fill[reg] = status_colour(r["status"])
    out = cv2.addWeighted(fill, alpha, out, 1 - alpha, 0)
    fs = max(0.45, max(img.shape[:2]) / 2200)
    for r in results:
        cs = [c.astype(np.int32) for c in contour_sets.get(r["name"], [])]
        if not cs:
            continue
        cv2.drawContours(out, cs, -1, status_colour(r["status"]), th)
        reg = region_sets.get(r["name"])
        if reg is not None and reg.any():
            # tag goes at the point deepest inside the part's own pixels
            dt = cv2.distanceTransform(np.pad(reg, 1).astype(np.uint8), cv2.DIST_L2, 3)[1:-1, 1:-1]
            cy, cx = np.unravel_index(int(np.argmax(dt)), dt.shape)
            label = str(r["id"])
            (tw, tht), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, fs, 2)
            cv2.rectangle(out, (cx - tw // 2 - 3, cy - tht // 2 - 4),
                          (cx + tw // 2 + 3, cy + tht // 2 + 4), (0, 0, 0), -1)
            cv2.putText(out, label, (cx - tw // 2, cy + tht // 2), cv2.FONT_HERSHEY_SIMPLEX,
                        fs, status_colour(r["status"]), 2, cv2.LINE_AA)
    return out


def compose_panel(cad_vis, real_vis, results, title):
    H = 640
    def fit(im):
        return cv2.resize(im, (int(im.shape[1] * H / im.shape[0]), H), interpolation=cv2.INTER_AREA)
    a, b = fit(cad_vis), fit(real_vis)
    shown = [r for r in results if r["status"] != "NOT_VISIBLE"]
    hidden = len(results) - len(shown)
    line_h = 22
    legend_w = 420
    legend_h = max(H, 90 + line_h * len(shown))
    legend = np.full((legend_h, legend_w, 3), 30, np.uint8)
    cv2.putText(legend, "Parts", (12, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    for i, r in enumerate(shown):
        y = 62 + i * line_h
        col = status_colour(r["status"])
        cv2.putText(legend, f"{r['id']}", (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.47, col, 1, cv2.LINE_AA)
        cv2.putText(legend, short_name(r["name"]), (44, y), cv2.FONT_HERSHEY_SIMPLEX, 0.47, col, 1, cv2.LINE_AA)
        cv2.putText(legend, r["status"], (318, y), cv2.FONT_HERSHEY_SIMPLEX, 0.47, col, 1, cv2.LINE_AA)
    if hidden:
        cv2.putText(legend, f"+ {hidden} part(s) not visible in this view",
                    (12, 62 + len(shown) * line_h + 10), cv2.FONT_HERSHEY_SIMPLEX, 0.45, GREY, 1, cv2.LINE_AA)
    body_h = max(H, legend_h)
    def pad(im):
        return cv2.copyMakeBorder(im, 0, body_h - im.shape[0], 0, 0, cv2.BORDER_CONSTANT, value=(30, 30, 30))
    body = np.hstack([pad(a), np.full((body_h, 6, 3), 30, np.uint8), pad(b), legend])
    head = np.full((56, body.shape[1], 3), 20, np.uint8)
    cv2.putText(head, title, (12, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(head, "CAD", (12, 51), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)
    cv2.putText(head, "REAL", (a.shape[1] + 18, 51), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)
    return np.vstack([head, body])


# --------------------------------------------------------------------------- #
# 5. Position & size (Problem Statement 2, working baseline)
# --------------------------------------------------------------------------- #
def locate_part(gxx, gxy, gyy, region, scales=tuple(np.round(np.geomspace(0.8, 1.3, 13), 3)), search=0.45):
    """Find where the part's CAD outline fits the photo's edges best near its
    expected spot, searching translation (+-search x part radius) and scale.

    Fit = mean of (g . n)^2 along the outline, i.e. only edges running ALONG
    the outline count (same idea as the presence test). Because
    (g.n)^2 = gx^2 nx^2 + 2 gx gy nx ny + gy^2 ny^2, it splits into three
    template matches, so every shift is scored at once.
    Returns dict(dx, dy, scale, fit) in CAD-frame pixels."""
    ys, xs = np.nonzero(region)
    cx, cy = xs.mean(), ys.mean()
    R = np.sqrt(region.sum() / np.pi)
    S = int(search * R) + 2
    pad = int(max(scales) * max(xs.max() - xs.min(), ys.max() - ys.min()) / 2) + S + 8
    H, W = region.shape
    x0, y0 = max(0, int(cx) - pad), max(0, int(cy) - pad)
    x1, y1 = min(W, int(cx) + pad + 1), min(H, int(cy) + pad + 1)
    reg = region[y0:y1, x0:x1].astype(np.float32)
    A, B, C = gxx[y0:y1, x0:x1], gxy[y0:y1, x0:x1], gyy[y0:y1, x0:x1]
    ccx, ccy = cx - x0, cy - y0
    bw = max(2, int(round(0.06 * R)))
    best = None
    for s in scales:
        M = np.float32([[s, 0, ccx - s * ccx], [0, s, ccy - s * ccy]])
        rs = cv2.warpAffine(reg, M, (reg.shape[1], reg.shape[0]), flags=cv2.INTER_LINEAR)
        mb = cv2.GaussianBlur(rs, (0, 0), bw)
        nx, ny = cv2.Sobel(mb, cv2.CV_32F, 1, 0), cv2.Sobel(mb, cv2.CV_32F, 0, 1)
        nn = np.hypot(nx, ny)
        band = (nn > 0.25 * nn.max()).astype(np.float32)
        if band.sum() < 10:
            continue
        nx, ny = nx / (nn + 1e-9), ny / (nn + 1e-9)
        by, bx = np.nonzero(band)
        tx0, ty0, tx1, ty1 = bx.min(), by.min(), bx.max() + 1, by.max() + 1
        sl = (slice(ty0, ty1), slice(tx0, tx1))
        T1, T2, T3 = (band * nx * nx)[sl], (band * 2 * nx * ny)[sl], (band * ny * ny)[sl]
        sx0, sy0, sx1, sy1 = tx0 - S, ty0 - S, tx1 + S, ty1 + S
        if sx0 < 0 or sy0 < 0 or sx1 > A.shape[1] or sy1 > A.shape[0]:
            continue
        win = (slice(sy0, sy1), slice(sx0, sx1))
        resp = (cv2.matchTemplate(A[win], T1, cv2.TM_CCORR) + cv2.matchTemplate(B[win], T2, cv2.TM_CCORR)
                + cv2.matchTemplate(C[win], T3, cv2.TM_CCORR)) / band[sl].sum()
        # mild preference for small moves, so flat texture doesn't drag the fit around
        yy, xx = np.mgrid[0:resp.shape[0], 0:resp.shape[1]]
        resp = resp * (1 - 0.15 * np.hypot(xx - S, yy - S) / (S + 1e-6))
        resp = resp * (1 - 0.15 * abs(np.log(s)) / np.log(1.25))     # and for no size change
        _, mx, _, loc = cv2.minMaxLoc(resp)
        if best is None or mx > best["fit"]:
            best = dict(dx=float(loc[0] - S), dy=float(loc[1] - S), scale=float(s), fit=float(mx))
    if best is None:
        best = dict(dx=0.0, dy=0.0, scale=1.0, fit=0.0)
    best["radius"] = float(R)
    return best


def edge_energy_maps(gx, gy, noise, clip=8.0):
    """gx^2, gx*gy, gy^2 of the noise-normalised gradient, with very strong
    edges clipped so one shiny highlight can't dominate a fit."""
    gxn, gyn = gx / noise, gy / noise
    m = np.hypot(gxn, gyn)
    f = np.minimum(1.0, clip / (m + 1e-6))
    gxn, gyn = gxn * f, gyn * f
    return gxn * gxn, gxn * gyn, gyn * gyn


def judge_geometry(rec, loc, ref_loc, tol_pos_pct, tol_size_pct, mm_per_px):
    """Turn a located part into PS2 numbers + verdict."""
    if ref_loc is not None:            # relative to the known-good photo
        dx, dy = loc["dx"] - ref_loc["dx"], loc["dy"] - ref_loc["dy"]
        scale = loc["scale"] / ref_loc["scale"]
        basis = "vs reference photo"
    else:                               # relative to the CAD
        dx, dy, scale, basis = loc["dx"], loc["dy"], loc["scale"], "vs CAD"
    if ref_loc is not None and loc["fit"] < 0.9 * ref_loc["fit"]:
        rec.update(ps2_basis="vs reference photo", ps2_verdict="UNMEASURABLE",
                   ps2_note="outline much less visible than in the reference (covered or damaged?) - "
                            "position and size cannot be measured reliably",
                   fit_vs_reference=round(loc["fit"] / (ref_loc["fit"] + 1e-9), 2))
        return rec
    size = 2 * loc["radius"]
    off_px = float(np.hypot(dx, dy))
    off_pct = 100 * off_px / size
    size_err = 100 * (scale - 1)
    verdict = "OK"
    if off_pct > tol_pos_pct:
        verdict = "MISPLACED"
    if abs(size_err) > tol_size_pct:
        verdict = "WRONG_SIZE" if verdict == "OK" else "MISPLACED+WRONG_SIZE"
    rec.update(ps2_basis=basis, offset_px=round(off_px, 1), offset_dx=round(dx, 1), offset_dy=round(dy, 1),
               offset_pct=round(off_pct, 1), size_ratio=round(scale, 3), size_err_pct=round(size_err, 1),
               ps2_verdict=verdict)
    if mm_per_px:
        rec["offset_mm"] = round(off_px * mm_per_px, 2)
    return rec


GEO_COL = {"OK": GREEN, "MISPLACED": RED, "WRONG_SIZE": ORANGE, "MISPLACED+WRONG_SIZE": RED,
           "UNMEASURABLE": GREY}


def draw_geometry(img, results, real_cs, H_full_inv_pt):
    """Arrows from expected centre to measured centre, in the original photo."""
    out = img.copy()
    th = max(2, int(round(max(img.shape[:2]) / 500)))
    fs = max(0.45, max(img.shape[:2]) / 2200)
    for r in results:
        if "ps2_verdict" not in r:
            continue
        col = GEO_COL[r["ps2_verdict"]]
        cs = [c.astype(np.int32) for c in real_cs.get(r["name"], [])]
        if r.get("_area_frac", 0) < 0.04:
            cv2.drawContours(out, cs, -1, col, th)
        if r["ps2_verdict"] == "UNMEASURABLE":
            continue
        e = H_full_inv_pt(r["_cx"], r["_cy"])
        a = H_full_inv_pt(r["_cx"] + r["_mdx"], r["_cy"] + r["_mdy"])
        cv2.circle(out, e, 2 * th, (255, 255, 255), -1)
        if np.hypot(a[0] - e[0], a[1] - e[1]) > 2:
            cv2.arrowedLine(out, e, a, col, th + 1, tipLength=0.3)
        if r["ps2_verdict"] != "OK":
            txt = f"#{r['id']}  offset {r['offset_pct']:.0f}%  size x{r['size_ratio']:.2f}"
            f2 = fs * 1.15
            (tw, tht), bl = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, f2, 2)
            x0 = min(max(5, a[0] + int(2.2 * r["_rad_px"]) if "_rad_px" in r else a[0] + 40), out.shape[1] - tw - 14)
            y0 = max(tht + 12, a[1] - 10)
            cv2.rectangle(out, (x0 - 7, y0 - tht - 8), (x0 + tw + 7, y0 + bl + 4), (255, 255, 255), -1)
            cv2.rectangle(out, (x0 - 7, y0 - tht - 8), (x0 + tw + 7, y0 + bl + 4), col, max(1, th // 2))
            cv2.putText(out, txt, (x0, y0), cv2.FONT_HERSHEY_SIMPLEX, f2, (40, 40, 40), 2, cv2.LINE_AA)
    return out


# --------------------------------------------------------------------------- #
# 6. Backend API (used by the command line and by app.py)
# --------------------------------------------------------------------------- #
DEFAULTS = dict(min_contrast=2.0, min_score=1.5, min_ref_sim=0.5, min_pixels=None,
                no_align=False, tol_pos_pct=20.0, tol_size_pct=20.0, mm_per_px=None)


def shrink(img, max_side):
    """Downscale an image so its longest side is at most max_side (no-op if smaller)."""
    if not max_side or max(img.shape[:2]) <= max_side:
        return img
    s = max_side / max(img.shape[:2])
    return cv2.resize(img, (int(round(img.shape[1] * s)), int(round(img.shape[0] * s))),
                      interpolation=cv2.INTER_AREA)


class CadModel:
    """Everything derived from the CAD side: part regions, labels, CAD image."""

    def __init__(self, part_map, mask, cad_bgr=None, min_pixels=None, max_side=None):
        self.part_map = part_map
        if max_side and max(mask.shape[:2]) > max_side:      # work at reduced resolution
            s = max_side / max(mask.shape[:2])
            nh, nw = int(round(mask.shape[0] * s)), int(round(mask.shape[1] * s))
            yi = np.minimum((np.arange(nh) / s).astype(int), mask.shape[0] - 1)
            xi = np.minimum((np.arange(nw) / s).astype(int), mask.shape[1] - 1)
            mask = mask[yi][:, xi]                            # nearest: keeps label values intact
            if cad_bgr is not None:
                cad_bgr = cv2.resize(cad_bgr, (nw, nh), interpolation=cv2.INTER_AREA)
        regions, self.mask_note = part_masks(mask, part_map)
        self.regions = {n: clean_region(r) for n, r in regions.items()}
        self.h, self.w = mask.shape[:2]
        self.labels = np.zeros((self.h, self.w), np.int32)
        for i, (name, reg) in enumerate(self.regions.items(), 1):
            self.labels[reg] = i
        if cad_bgr is None:
            # no render given: draw a flat-shaded stand-in from the mask so the
            # alignment still has part outlines to lock on to
            shade = ((self.labels * 47) % 160 + 60) * (self.labels > 0)
            cad_bgr = cv2.cvtColor(shade.astype(np.uint8), cv2.COLOR_GRAY2BGR)
            self.cad_note = "CAD render synthesised from the mask"
        else:
            self.cad_note = "CAD render provided"
            if cad_bgr.shape[:2] != (self.h, self.w):
                cad_bgr = cv2.resize(cad_bgr, (self.w, self.h), interpolation=cv2.INTER_AREA)
        self.cad = cad_bgr
        self.cad_gray = cv2.cvtColor(cad_bgr, cv2.COLOR_BGR2GRAY)
        self.fg = (self.labels > 0) | (self.cad_gray > 10)
        self.diag = float(np.hypot(self.h, self.w))
        self.sigma = max(1.0, self.diag / 2000)
        self.min_pixels = min_pixels or max(30, int(1e-4 * self.h * self.w))
        # hidden parts are only ever counted, so keep their pixel count, not their full-frame mask
        self.region_px = {n: int(r.sum()) for n, r in self.regions.items()}
        self.regions = {n: r for n, r in self.regions.items() if self.region_px[n] >= self.min_pixels}


def align_photo(model, img, ref=None, no_align=False):
    """Align a photo to the CAD frame. Returns a dict with the warp and helpers."""
    S = np.diag([model.w / img.shape[1], model.h / img.shape[0], 1.0])
    small = cv2.resize(img, (model.w, model.h), interpolation=cv2.INTER_AREA)
    Hs, method, sc = None, None, float("nan")
    if no_align:
        Hs, method = np.eye(3), "none"
    elif ref is not None:
        Ht = photo_to_photo(small, ref["small"])
        if Ht is not None:
            Hs, method = ref["H"] @ Ht, "via reference photo"
    if Hs is None:
        Hs, method, sc = align_to_cad(small, model.cad_gray, model.labels, model.fg)
    warped = cv2.warpPerspective(small, Hs, (model.w, model.h))
    gray = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)
    g = cv2.GaussianBlur(gray.astype(np.float32), (0, 0), model.sigma)
    gx, gy = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    valid = cv2.warpPerspective(np.ones((model.h, model.w), np.uint8), Hs, (model.w, model.h)) > 0
    sel = model.fg & valid
    mag = cv2.magnitude(gx, gy)
    noise = float(np.median(mag[sel if sel.any() else valid])) + 1e-3
    return dict(img=img, small=small, H=Hs, H_full=Hs @ S, method=method, score=sc, warped=warped,
                gray=gray, gx=gx, gy=gy, valid=valid, noise=noise,
                energy=edge_energy_maps(gx, gy, noise), grad=gradient_map(gray, model.sigma))


def inspect_photo(model, al, ref=None, params=None):
    """Problem 1 (+ Problem 2 measurements) for one aligned photo."""
    p = dict(DEFAULTS, **(params or {}))
    results, cad_cs, real_cs = [], {}, {}
    Hinv = np.linalg.inv(al["H_full"])
    for idx, name in enumerate(model.part_map, 1):
        n_px = model.region_px.get(name, 0)
        reg = model.regions.get(name)
        rec = dict(id=idx, name=name, pixel_value=model.part_map[name], visible_pixels=n_px)
        if reg is None or n_px < (p["min_pixels"] or model.min_pixels):
            rec.update(status="NOT_VISIBLE", reason="too few pixels visible in the CAD view to judge")
            results.append(rec)
            continue
        if al["valid"][reg].mean() < 0.5:
            rec.update(status="NOT_VISIBLE", reason="part falls outside the real photo")
            results.append(rec)
            continue
        cnts, _ = cv2.findContours(reg.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cad_cs[name] = [c.astype(np.float32) for c in cnts]
        real_cs[name] = [cv2.perspectiveTransform(c.astype(np.float32), Hinv) for c in cnts]

        on, inside, outside = outline_edge_bands(al["gx"], al["gy"], reg, model.diag)
        on = on or 0.0
        base = inside if inside is not None else outside
        contrast = on / al["noise"]
        on_inside = on / base if base else 99.0
        score = contrast * min(on_inside, 10.0)
        present_cad = contrast >= p["min_contrast"] and score >= p["min_score"]
        rec.update(contrast=round(contrast, 2), on_inside=round(on_inside, 2), score=round(score, 2))
        if not present_cad:
            rec["reason"] = ("no clear edge on the CAD outline" if contrast < p["min_contrast"]
                             else "edges sit inside the outline (e.g. an empty hole)")
        status = "PRESENT" if present_cad else "ABSENT"
        if ref is not None:
            R = np.sqrt(n_px / np.pi)
            sim = reference_similarity(al["grad"], ref["grad"], reg, max(3, int(0.3 * R)))
            rec["reference_similarity"] = round(sim, 3)
            if sim < p["min_ref_sim"] and present_cad:
                status = "CHANGED"
                rec["reason"] = ("looks present but differs from the reference photo "
                                 "(moved, covered, damaged or different part)")
            elif sim < p["min_ref_sim"]:
                rec["reason"] = rec.get("reason", "") + "; differs from the reference photo"
        rec["status"] = status

        # ---- Problem 2: where is it really, and how big? (present-looking parts only)
        area_frac = n_px / (model.h * model.w)
        if status in ("PRESENT", "CHANGED") and area_frac > 0.15:
            rec["ps2_note"] = "large part: it defines the frame the alignment fits, so its position is not judged"
        elif status in ("PRESENT", "CHANGED"):
            loc = locate_part(*al["energy"], reg)
            ref_loc = locate_part(*ref["energy"], reg) if ref is not None else None
            judge_geometry(rec, loc, ref_loc, p["tol_pos_pct"], p["tol_size_pct"], p["mm_per_px"])
            ys, xs = np.nonzero(reg)
            rec["_cx"], rec["_cy"] = float(xs.mean()), float(ys.mean())
            rec["_mdx"], rec["_mdy"] = loc["dx"], loc["dy"]
            rec["_area_frac"] = area_frac
            rec["_rad_px"] = float(np.sqrt(n_px / np.pi)) * float(np.sqrt(abs(np.linalg.det(Hinv[:2, :2]))))
        results.append(rec)
    return results, cad_cs, real_cs


def render_outputs(model, al, results, cad_cs, real_cs, title):
    img = al["img"]
    Hinv = np.linalg.inv(al["H_full"])
    cad_regs = {n: model.regions[n] for n in cad_cs}
    real_regs = {n: cv2.warpPerspective(model.regions[n].astype(np.uint8), Hinv,
                                        (img.shape[1], img.shape[0]), flags=cv2.INTER_NEAREST) > 0
                 for n in cad_cs}
    cad_vis = draw_parts(model.cad, results, cad_cs, cad_regs)
    real_vis = draw_parts(img, results, real_cs, real_regs)
    panel = compose_panel(cad_vis, real_vis, results, title)
    # Problem 1 as worded: (1) present parts on CAD + real, (2) absent parts on real
    present = [r for r in results if r["status"] in ("PRESENT", "CHANGED")]
    absent = [r for r in results if r["status"] == "ABSENT"]
    cad_present = draw_parts(model.cad, present, cad_cs, cad_regs)
    real_present = draw_parts(img, present, real_cs, real_regs)
    real_absent = draw_parts(img, absent, real_cs, real_regs, alpha=0.45)

    def to_photo(x, y):
        q = cv2.perspectiveTransform(np.float32([[[x, y]]]), Hinv)[0, 0]
        return int(round(q[0])), int(round(q[1]))
    geo = draw_geometry(img, results, real_cs, to_photo)
    chk = al["warped"].copy()
    cv2.drawContours(chk, [c.astype(np.int32) for cs in cad_cs.values() for c in cs], -1,
                     (0, 255, 255), max(1, int(model.sigma)))
    return dict(panel=panel, cad_overlay=cad_vis, real_overlay=real_vis, geometry=geo, alignment_check=chk,
                cad_present=cad_present, real_present=real_present, real_absent=real_absent)


def prepare_reference(model, ref_img, no_align=False):
    al = align_photo(model, ref_img, None, no_align)
    return dict(small=al["small"], H=al["H"], grad=al["grad"], energy=al["energy"],
                method=al["method"], score=al["score"])


def summarise(results):
    count = lambda s: sum(r["status"] == s for r in results)
    return dict(present=count("PRESENT"), absent=count("ABSENT"), changed=count("CHANGED"),
                not_visible=count("NOT_VISIBLE"),
                misplaced=sum("MISPLACED" in r.get("ps2_verdict", "") for r in results),
                wrong_size=sum("WRONG_SIZE" in r.get("ps2_verdict", "") for r in results))


def public(results):
    """Results without the internal drawing fields."""
    return [{k: v for k, v in r.items() if not k.startswith("_")} for r in results]


def run_inspection(model, photos, reference=None, params=None):
    """photos: list of (name, bgr image). Returns one dict per photo."""
    p = dict(DEFAULTS, **(params or {}))
    ref = prepare_reference(model, reference, p["no_align"]) if reference is not None else None
    out = []
    for name, img in photos:
        al = align_photo(model, img, ref, p["no_align"])
        results, cad_cs, real_cs = inspect_photo(model, al, ref, p)
        s = summarise(results)
        title = (f"{name}: {s['present']} present, {s['absent']} absent"
                 + (f", {s['changed']} changed" if ref is not None else "")
                 + f"   (align: {al['method']})")
        images = render_outputs(model, al, results, cad_cs, real_cs, title)
        out.append(dict(name=name, alignment=al["method"],
                        alignment_score=None if np.isnan(al["score"]) else round(al["score"], 3),
                        summary=s, parts=results, images=images))
    return out


# --------------------------------------------------------------------------- #
# Command line
# --------------------------------------------------------------------------- #
def discover(folder):
    """Find inputs in a folder whatever naming scheme was used."""
    files = sorted(glob.glob(os.path.join(folder, "*")))
    low = {f: os.path.basename(f).lower() for f in files}
    pick = lambda pred: [f for f in files if pred(low[f])]
    img_ext = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")
    jsons = pick(lambda n: n.endswith(".json"))
    masks = pick(lambda n: "mask" in n and n.endswith(img_ext))
    cads = pick(lambda n: ("cad" in n or n.startswith("fg")) and "mask" not in n and n.endswith(img_ext))
    reals = pick(lambda n: ("real" in n or n.startswith("bg")) and n.endswith(img_ext))
    return (jsons[0] if jsons else None, masks[0] if masks else None,
            cads[0] if cads else None, reals)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--folder", help="folder holding json, mask, CAD and real images")
    ap.add_argument("--real", nargs="+", help="real photo(s) to inspect")
    ap.add_argument("--cad", help="CAD render (e.g. FG_00.png); optional - synthesised from the mask if absent")
    ap.add_argument("--mask", help="label mask (e.g. Mask_00_00.bmp)")
    ap.add_argument("--json", help="part name -> pixel value map (e.g. 0000.json)")
    ap.add_argument("--reference", help="optional known-good real photo (all parts present)")
    ap.add_argument("--out", default="output", help="output folder")
    ap.add_argument("--min-contrast", type=float, default=DEFAULTS["min_contrast"],
                    help="edge strength on the CAD outline, in multiples of the scene's typical "
                         "edge strength, needed to call a part present")
    ap.add_argument("--min-score", type=float, default=DEFAULTS["min_score"],
                    help="minimum outline score = contrast x on/inside. on/inside compares edges ON "
                         "the outline with edges just INSIDE it, which catches empty holes "
                         "(smaller than the part they held)")
    ap.add_argument("--min-ref-sim", type=float, default=DEFAULTS["min_ref_sim"],
                    help="similarity to the reference photo below which a part is CHANGED/ABSENT")
    ap.add_argument("--min-pixels", type=int, default=None,
                    help="parts with fewer visible mask pixels are reported NOT_VISIBLE "
                         "(default: 0.01%% of the image area, at least 30)")
    ap.add_argument("--tol-pos", type=float, default=DEFAULTS["tol_pos_pct"],
                    help="Problem 2: allowed position offset, %% of the part's size")
    ap.add_argument("--tol-size", type=float, default=DEFAULTS["tol_size_pct"],
                    help="Problem 2: allowed size error, %%")
    ap.add_argument("--mm-per-px", type=float, default=None,
                    help="Problem 2: millimetres per CAD-image pixel, to report offsets in mm")
    ap.add_argument("--no-align", action="store_true", help="assume real and CAD are already aligned")
    args = ap.parse_args()

    jpath, mpath, cpath, reals = (None, None, None, [])
    if args.folder:
        jpath, mpath, cpath, reals = discover(args.folder)
    jpath, mpath, cpath = args.json or jpath, args.mask or mpath, args.cad or cpath
    reals = args.real or reals
    if args.reference and not args.real:
        reals = [r for r in reals if os.path.abspath(r) != os.path.abspath(args.reference)] or reals
    missing = [n for n, v in (("json", jpath), ("mask", mpath)) if not v]
    if missing or not reals:
        sys.exit(f"Missing inputs: {missing + ([] if reals else ['real'])}. Pass them explicitly.")

    print(f"JSON : {jpath}\nMASK : {mpath}\nCAD  : {cpath or '(none - synthesised from mask)'}\n"
          f"REAL : {', '.join(reals)}")
    if args.reference:
        print(f"REF  : {args.reference}")

    model = CadModel(load_part_map(jpath), load_mask(mpath), read_bgr(cpath) if cpath else None,
                     args.min_pixels)
    print(f"{len(model.part_map)} parts in JSON; mask {model.w}x{model.h} ({model.mask_note}; {model.cad_note})")
    params = dict(min_contrast=args.min_contrast, min_score=args.min_score, min_ref_sim=args.min_ref_sim,
                  no_align=args.no_align, tol_pos_pct=args.tol_pos, tol_size_pct=args.tol_size,
                  mm_per_px=args.mm_per_px)
    photos = [(os.path.splitext(os.path.basename(r))[0], read_bgr(r)) for r in reals]
    reference = read_bgr(args.reference) if args.reference else None
    runs = run_inspection(model, photos, reference, params)

    os.makedirs(args.out, exist_ok=True)
    for run in runs:
        stem, im = run["name"], run["images"]
        cv2.imwrite(os.path.join(args.out, f"{stem}_result.png"), im["panel"])
        for key in ("real_overlay", "cad_overlay", "geometry", "alignment_check"):
            cv2.imwrite(os.path.join(args.out, f"{stem}_{key}.jpg"), im[key], [cv2.IMWRITE_JPEG_QUALITY, 90])
        has_ref = reference is not None
        print(f"\n== {stem}  (alignment: {run['alignment']}"
              + ("" if run["alignment_score"] is None else f", edge overlap {run['alignment_score']:.3f}") + ")")
        print(f"{'#':>3} {'part':<30}{'status':<12}{'contrast':>9}{'on/in':>7}{'score':>7}"
              + ("  ref_sim" if has_ref else "") + "   | PS2: offset  size  verdict")
        for r in run["parts"]:
            if r["status"] == "NOT_VISIBLE":
                continue
            line = f"{r['id']:>3} {short_name(r['name'], 29):<30}{r['status']:<12}"
            line += f"{r['contrast']:>9.1f}{r['on_inside']:>7.2f}{r['score']:>7.1f}"
            if has_ref:
                line += f"{r['reference_similarity']:>9.2f}"
            if r.get("ps2_verdict") == "UNMEASURABLE":
                line += "   |     -      -    UNMEASURABLE"
            elif "ps2_verdict" in r:
                line += f"   | {r['offset_pct']:>5.0f}% x{r['size_ratio']:.2f}  {r['ps2_verdict']}"
            print(line)
        if run["summary"]["not_visible"]:
            print(f"    ({run['summary']['not_visible']} part(s) not visible in this view)")

    with open(os.path.join(args.out, "report.json"), "w") as f:
        json.dump(dict(cad=cpath, mask=mpath, json=jpath, reference=args.reference,
                       results=[dict(real_image=r["name"], alignment=r["alignment"],
                                     alignment_score=r["alignment_score"], summary=r["summary"],
                                     present=[p["name"] for p in r["parts"] if p["status"] == "PRESENT"],
                                     absent=[p["name"] for p in r["parts"] if p["status"] == "ABSENT"],
                                     changed=[p["name"] for p in r["parts"] if p["status"] == "CHANGED"],
                                     not_visible=[p["name"] for p in r["parts"] if p["status"] == "NOT_VISIBLE"],
                                     parts=public(r["parts"])) for r in runs]),
                  f, indent=2, default=str)
    print(f"\nOutputs written to {os.path.abspath(args.out)}")


if __name__ == "__main__":
    main()

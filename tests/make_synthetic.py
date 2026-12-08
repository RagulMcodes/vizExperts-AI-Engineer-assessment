"""Build a synthetic test case that looks like the VizExperts TestCase2 data:
a grey panel with a cover plate held by 4 hex bolts.

Writes to tests/synthetic/:
  FG_00.png              CAD render (coloured parts on black)
  Mask_00_00.bmp         palettised label mask (values 1..6, look almost black)
  0000.json              part name -> pixel value
  BG_00.png              real-looking photo, all parts present
  BG_00_TestImage.png    bolt 4 missing
  BG_00_TestImage2.png   bolts 1 and 2 missing
  BG_00_TestImage3.png   plate and all bolts missing
"""
import json
import os

import cv2
import numpy as np
from PIL import Image

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "synthetic")
W, H = 800, 600
PARTS = {"Body": 1, "Cover_Plate": 2, "Bolt_1": 3, "Bolt_2": 4, "Bolt_3": 5, "Bolt_4": 6}
BODY = np.array([[150, 110], [650, 100], [660, 520], [140, 510]], np.int32)
PLATE = np.array([[300, 210], [500, 205], [505, 400], [298, 405]], np.int32)
BOLTS = [(325, 235), (475, 232), (478, 375), (325, 378)]
R = 17


def hexagon(c, r, rot=0.0):
    a = np.deg2rad(np.arange(6) * 60 + rot)
    return np.stack([c[0] + r * np.cos(a), c[1] + r * np.sin(a)], 1).astype(np.int32)


def cad_and_mask():
    cad = np.zeros((H, W, 3), np.uint8)
    lab = np.zeros((H, W), np.uint8)
    cv2.fillPoly(cad, [BODY], (170, 160, 90)); cv2.fillPoly(lab, [BODY], PARTS["Body"])
    cv2.fillPoly(cad, [PLATE], (150, 90, 220)); cv2.fillPoly(lab, [PLATE], PARTS["Cover_Plate"])
    for i, c in enumerate(BOLTS, 1):
        hx = hexagon(c, R)
        cv2.fillPoly(cad, [hx], (40, 190, 230)); cv2.fillPoly(lab, [hx], PARTS[f"Bolt_{i}"])
        cv2.polylines(cad, [hx], True, (20, 120, 160), 2)
    return cad, lab


def real_photo(missing, seed):
    rng = np.random.default_rng(seed)
    S = 1.5
    big = (int(W * S), int(H * S))
    # busy "bed sheet" background
    img = rng.integers(60, 200, (big[1] // 12, big[0] // 12, 3)).astype(np.uint8)
    img = cv2.resize(img, big, interpolation=cv2.INTER_NEAREST)
    img = cv2.GaussianBlur(img, (0, 0), 2)
    sc = lambda p: (np.asarray(p) * S).astype(np.int32)
    # body with lighting gradient
    body_mask = np.zeros(img.shape[:2], np.uint8)
    cv2.fillPoly(body_mask, [sc(BODY)], 1)
    yy, xx = np.mgrid[0:big[1], 0:big[0]]
    shade = (120 + 0.04 * xx - 0.03 * yy).astype(np.float32)
    metal = np.dstack([shade + 6, shade + 4, shade]).clip(0, 255).astype(np.uint8)
    img[body_mask > 0] = metal[body_mask > 0]
    for c in BOLTS:                                     # holes always drilled in body
        cv2.circle(img, tuple(sc(c)), int(R * S * 0.45), (35, 35, 38), -1)
    if "Cover_Plate" not in missing:
        pl = sc(PLATE)
        cv2.fillPoly(img, [pl + 4], (70, 72, 75))       # shadow
        cv2.fillPoly(img, [pl], (150, 152, 150))
        cv2.polylines(img, [pl], True, (185, 187, 185), 2)
        for c in BOLTS:
            cv2.circle(img, tuple(sc(c)), int(R * S * 0.45), (35, 35, 38), -1)
    for i, c in enumerate(BOLTS, 1):
        if f"Bolt_{i}" in missing or "Cover_Plate" in missing:
            continue
        hx = hexagon(sc(c), R * S, rot=rng.uniform(0, 60))
        cv2.fillPoly(img, [hx + 3], (50, 50, 55))
        cv2.fillPoly(img, [hx], (175, 178, 180))
        cv2.circle(img, tuple(sc(c)), int(R * S * 0.55), (205, 208, 210), -1)
        cv2.polylines(img, [hx], True, (110, 110, 115), 2)
    # camera: small perspective change, blur, noise
    src = np.float32([[0, 0], [big[0], 0], [big[0], big[1]], [0, big[1]]])
    dst = src + rng.uniform(-35, 35, src.shape).astype(np.float32)
    M = cv2.getPerspectiveTransform(src, dst)
    img = cv2.warpPerspective(img, M, big, borderMode=cv2.BORDER_REFLECT)
    img = cv2.GaussianBlur(img, (0, 0), 1.0)
    img = np.clip(img.astype(np.float32) + rng.normal(0, 6, img.shape), 0, 255).astype(np.uint8)
    return img


def main():
    os.makedirs(OUT, exist_ok=True)
    cad, lab = cad_and_mask()
    cv2.imwrite(os.path.join(OUT, "FG_00.png"), cad)
    pal = Image.fromarray(lab).convert("P")
    palette = [0, 0, 0] + sum(([min(255, 40 + 25 * i), 0, 10] for i in range(1, 256)), [])
    pal.putpalette(palette[:768])
    pal.save(os.path.join(OUT, "Mask_00_00.bmp"))
    with open(os.path.join(OUT, "0000.json"), "w") as f:
        json.dump(PARTS, f, indent=2)
    cases = {"BG_00.png": (set(), 1), "BG_00_TestImage.png": ({"Bolt_4"}, 2),
             "BG_00_TestImage2.png": ({"Bolt_1", "Bolt_2"}, 3),
             "BG_00_TestImage3.png": ({"Cover_Plate"}, 4)}
    truth = {}
    for name, (missing, seed) in cases.items():
        cv2.imwrite(os.path.join(OUT, name), real_photo(missing, seed))
        gone = set(missing)
        if "Cover_Plate" in missing:
            gone |= {f"Bolt_{i}" for i in range(1, 5)}
        truth[name] = sorted(gone)
    with open(os.path.join(OUT, "ground_truth.json"), "w") as f:
        json.dump(truth, f, indent=2)
    print("wrote", OUT)


if __name__ == "__main__":
    main()

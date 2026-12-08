"""
Shared pieces for the web app (app.py) and the pre-compute script (precompute.py):
the two bundled test cases, one function that analyses a set of inputs and
packages the results for display, and save/load of pre-computed results.
"""
import json
import os

import cv2
import numpy as np

import inspect_parts as ip

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data", "AI_sample_CAD")
PRECOMPUTED = os.path.join(HERE, "precomputed")

MAX_SIDE = 2000          # processing resolution (keeps a live run well under 1 GB of memory)
DISPLAY_W = 1600         # width of images shown in the app

# The VizExperts data. Test case 1 = the Drive folder's top level (the box),
# test case 2 = its TestCase2 sub-folder (the panel with the cover plate).
CASES = {
    "case1": dict(
        title="Test case 1", subtitle="Box: 3 test photos checked against the CAD and a known-good photo",
        folder=DATA, photos=["BG_00_TestImage.png", "BG_00_TestImage2.png", "BG_00_TestImage3.png"],
        reference="BG_00.png", cad="FG_00.png", mask="Mask_00_00.bmp", json="0000.json"),
    "case2": dict(
        title="Test case 2", subtitle="Panel with cover plate: 1 photo checked against the CAD",
        folder=os.path.join(DATA, "TestCase2"), photos=["BG_00.png"],
        reference=None, cad="FG_00.png", mask="Mask_00_00.bmp", json="0000.json"),
}

PARAM_KEYS = ("min_score", "min_contrast", "min_ref_sim", "tol_pos_pct", "tol_size_pct")
DEFAULT_PARAMS = {k: float(ip.DEFAULTS[k]) for k in PARAM_KEYS}


def case_files(case_id):
    c = CASES[case_id]
    p = lambda f: os.path.join(c["folder"], f) if f else None
    return dict(photos=[p(f) for f in c["photos"]], reference=p(c["reference"]),
                cad=p(c["cad"]), mask=p(c["mask"]), json=p(c["json"]))


def _jpg(img, width=DISPLAY_W, q=88):
    if img.shape[1] > width:
        img = cv2.resize(img, (width, int(img.shape[0] * width / img.shape[1])), interpolation=cv2.INTER_AREA)
    return cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])[1].tobytes()


def analyse(part_map, mask, cad, photos, reference, params, progress=None):
    """photos: list of (name, bgr). Returns a JSON-friendly dict plus JPEG bytes per image.
    progress: optional callback(message)."""
    say = progress or (lambda m: None)
    p = dict(ip.DEFAULTS, **params)
    model = ip.CadModel(part_map, mask, ip.shrink(cad, MAX_SIDE) if cad is not None else None,
                        max_side=MAX_SIDE)
    ref = None
    if reference is not None:
        say("Aligning the reference photo")
        ref = ip.prepare_reference(model, ip.shrink(reference, MAX_SIDE))
    out = dict(params={k: p[k] for k in PARAM_KEYS}, n_parts=len(part_map),
               mask_note=model.mask_note, cad_note=model.cad_note,
               has_reference=ref is not None, photos=[])
    for i, (name, img) in enumerate(photos, 1):
        say(f"Checking photo {i} of {len(photos)}: {name}")
        al = ip.align_photo(model, ip.shrink(img, MAX_SIDE), ref)
        results, cad_cs, real_cs = ip.inspect_photo(model, al, ref, p)
        imgs = ip.render_outputs(model, al, results, cad_cs, real_cs, name)
        out["photos"].append(dict(
            name=name, alignment=al["method"], summary=ip.summarise(results), parts=ip.public(results),
            images=dict(cad=_jpg(imgs["cad_overlay"]), real=_jpg(imgs["real_overlay"]),
                        cad_present=_jpg(imgs["cad_present"]), real_present=_jpg(imgs["real_present"]),
                        real_absent=_jpg(imgs["real_absent"]),
                        geometry=_jpg(imgs["geometry"]), alignment=_jpg(imgs["alignment_check"]))))
        del al
    return out


def save(case_id, result):
    d = os.path.join(PRECOMPUTED, case_id)
    os.makedirs(d, exist_ok=True)
    meta = dict(result, photos=[])
    for k, ph in enumerate(result["photos"]):
        files = {}
        for key, data in ph["images"].items():
            fn = f"{k}_{key}.jpg"
            with open(os.path.join(d, fn), "wb") as f:
                f.write(data)
            files[key] = fn
        meta["photos"].append(dict(ph, images=files))
    with open(os.path.join(d, "results.json"), "w") as f:
        json.dump(meta, f, indent=1, default=str)


def load(case_id):
    d = os.path.join(PRECOMPUTED, case_id)
    fn = os.path.join(d, "results.json")
    if not os.path.exists(fn):
        return None
    with open(fn) as f:
        meta = json.load(f)
    for ph in meta["photos"]:
        ph["images"] = {k: open(os.path.join(d, v), "rb").read() for k, v in ph["images"].items()}
    return meta


def load_case_inputs(case_id):
    f = case_files(case_id)
    return dict(part_map=ip.load_part_map(f["json"]), mask=ip.load_mask(f["mask"]),
                cad=ip.read_bgr(f["cad"]),
                photos=[(os.path.splitext(os.path.basename(x))[0], ip.read_bgr(x)) for x in f["photos"]],
                reference=ip.read_bgr(f["reference"]) if f["reference"] else None)

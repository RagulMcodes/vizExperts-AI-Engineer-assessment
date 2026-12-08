# CAD vs Real: Part Presence Check

VizExperts AI Developer Intern assignment.

* **Problem 1 (working code):** for every part listed in the JSON, decide whether it is **present** or **absent** in the real photo, and highlight the result on both the CAD image and the real image.
* **Problem 2 (architecture + working baseline):** a design for checking whether present parts sit at the **correct location** and have the **correct dimensions**, plus a working first version that measures each present part's offset and size.
* **Web app** (`app.py`): opens on the provided data with both answers ready, in two tabs. Any input file or setting can be replaced and the analysis re-runs.

---

## Results on the provided data

| Dataset | Photo | What was done to the part | Problem 1 output | Problem 2 output |
|---|---|---|---|---|
| **TestCase2** (panel + cover plate) | `BG_00.png` | top 2 plate bolts removed (empty holes visible) | `Bolts_M8_1`, `Bolts_M8_2` **ABSENT**; the rest **PRESENT** | present parts all **OK** |
| **Box** (main folder) | `BG_00_TestImage.png` | top-right bolt + washer painted out | `..BRep_1.021` + `large_washer_1` **ABSENT** | the rest **OK** (0–6% offset, ×1.00 size) |
| | `BG_00_TestImage2.png` | top-right bolt + washer cut out and pasted back larger and rotated | with reference: those two **CHANGED** | bolt **WRONG_SIZE** (about 25% larger); washer **UNMEASURABLE** |
| | `BG_00_TestImage3.png` | top-left bolt head scribbled over | with reference: `..BRep_1.017` **CHANGED** | **UNMEASURABLE** (outline hidden) |
| | `BG_00.png` | complete assembly (used as the reference) | everything **PRESENT** | |

Without a reference photo, TestImage2 and TestImage3 read as all **PRESENT**: the edited parts still have edges where the CAD expects them. The reference comparison is what flags them.

The result images are in `results/`. Each `*_geometry.jpg` shows the Problem 2 measurement. Each `*_result.png` shows the CAD image and the photo side by side, with a legend. Green means present, red absent, orange changed. Parts that are hidden in this camera view (too few pixels in the mask) are reported **NOT_VISIBLE** instead of guessed: 24 of 32 in TestCase2 and 18 of 32 in the box.

---

## Web app

```bash
pip install -r requirements.txt
streamlit run app.py          # opens http://localhost:8501
```

The app opens on the VizExperts data with the answers already on screen:

* **Test case 1:** the box (Drive folder top level). Three test photos, each checked against the CAD and the known-good photo `BG_00.png`.
* **Test case 2:** the panel with the cover plate (`TestCase2`).

Switch between them at the top. Each photo's results are in two tabs, matching the problem statements:

* **Problem 1: Present or absent**
  1. *Parts present*, highlighted in the real image **and** the CAD image, with a part-by-part table.
  2. *Parts absent*, highlighted in the real image, with the reason for each.

  With a known-good photo, a part that is there but looks different from it (moved, covered, damaged, a different part) is marked **Needs review**.
* **Problem 2: Location and dimensions**. The **architecture** comes first: the diagram, what each stage does and why, and the design notes. Below it is a **working prototype** of its measurement stage on the selected photo (offset and size of each present part against the tolerances).

**Changing the data:** open **Input files** and replace any single file (photos, reference photo, CAD render, mask or JSON); the rest stay on the defaults. **Settings** holds the thresholds and tolerances. After any change, press **Run analysis**. It runs on the server (about 10 s for test case 2 and about 30–60 s for the three 12 MP box photos on the free cloud tier), at a working resolution of 2000 px. On the provided data that gives the same verdicts as full resolution, and memory stays around 700 MB. The default results are pre-computed (`python precompute.py` regenerates them) so the page opens instantly.

![Problem 1 tab: present parts](docs/ui_problem1.png)
![Problem 1 tab: absent parts](docs/ui_problem1_absent.png)
![Problem 2 tab: architecture](docs/ui_problem2.png)

### Deploying on Streamlit Community Cloud
1. Push this folder to a GitHub repository, including `data/`, `precomputed/` and `.streamlit/`. Every file is under GitHub's 100 MB limit.
2. On share.streamlit.io, choose **Create app**, pick the repository, set the main file to `app.py` and Python to 3.11 or 3.12, then **Deploy**.
3. `requirements.txt` uses `opencv-python-headless`, which works on the cloud servers (the regular `opencv-python` needs desktop graphics libraries they don't have).

---

## Quick start (command line)

The VizExperts data is included in `data/AI_sample_CAD/`, in the same layout as the shared Drive folder (box photos at the top level, `TestCase2/` inside). On Linux/macOS, one command sets everything up and runs both datasets:

```bash
./run.sh          # results appear in output/TestCase2/ and output/box/
```

Or run the steps by hand (any OS):

```bash
pip install -r requirements.txt
python inspect_parts.py --folder data/AI_sample_CAD/TestCase2 --out output/TestCase2
python inspect_parts.py --folder data/AI_sample_CAD --reference data/AI_sample_CAD/BG_00.png --out output/box
```

(The command line processes photos at full resolution.)

To point it at the data somewhere else:

```bash

# TestCase2: CAD vs a single photo
python inspect_parts.py --folder path/to/AI_sample_CAD/TestCase2 --out results/TestCase2

# Box: test photos compared with the CAD AND with the known-good photo BG_00.png
python inspect_parts.py --folder path/to/AI_sample_CAD --reference path/to/AI_sample_CAD/BG_00.png --out results/box_with_reference

# Box: CAD only (no reference photo)
python inspect_parts.py --folder path/to/AI_sample_CAD --out results/box_cad_only
```

`--folder` finds the JSON, mask, CAD render and real photos itself. It understands both the Drive folder's naming (`BG_*`, `FG_*`, `Mask_*`, `*.json`) and the assignment email's (`*_Real`, `*_CAD`, `*_Mask`, `*_PartNamesToPixelMap.json`). Files can also be passed explicitly with `--real/--cad/--mask/--json`.

Runtime on a laptop CPU is about 10 s for TestCase2 (6 MP) and 20–40 s per 12 MP box photo. The CAD render is optional (`--cad`); without it, one is synthesised from the mask. The same results were reproduced on TestCase2 and the box without the render.

### Outputs

| File | What it shows |
|---|---|
| `<name>_result.png` | CAD and real image side by side, with a numbered legend |
| `<name>_real_overlay.jpg` / `<name>_cad_overlay.jpg` | The same highlights on each image on its own, at full resolution |
| `<name>_geometry.jpg` | Problem 2: white dot = expected centre, arrow = measured centre; green OK, red misplaced, orange wrong size |
| `<name>_alignment_check.jpg` | CAD outlines (yellow) drawn over the warped photo. **Check this first**: if the outlines don't sit on the parts, the verdicts can't be trusted. |
| `report.json` | Present, absent, changed and not-visible lists for each photo, plus every score and the reason for each verdict |

### Synthetic test (no data needed)
```bash
python tests/make_synthetic.py
python inspect_parts.py --folder tests/synthetic --out sample_output
```
This builds a panel with a plate and 4 bolts, plus test photos with parts removed (`ground_truth.json`). All four synthetic photos are classified correctly.

---

## Problem 1: how it works

### 1. Read the inputs
* **JSON:** the provided layout `{"Mask_00_00.bmp": [{"Name": .., "StencilValue": ..}, ...]}` and also `{"Bolt": 10}`, `{"Bolt": [r,g,b]}`, `{"10": "Bolt"}` and `[{"name":..,"pixel":..}]`.
* **Mask:** in the provided BMPs the part ID (`StencilValue`) is stored in the **red channel**. That's why the masks look almost black: the values are only 1–32. The loader works out which channel holds the labels, and also handles grey, palettised and colour-coded masks.
* Anti-aliasing specks (stray 6–7-pixel blobs a part sometimes has elsewhere in the mask) are removed.
* Parts with fewer visible pixels than 0.01% of the image are **NOT_VISIBLE**, i.e. hidden behind other parts in this view.

### 2. Align the real photo to the CAD view
The photo and the render are taken from roughly the same viewpoint, but not pixel-for-pixel. Several candidate homographies are tried: identity, SIFT feature matching, and ECC (enhanced correlation) on **edge-magnitude images**. Edge images are used because a blue CAD render and a grey painted photo look nothing alike in colour, but their outlines match. The candidate whose warped edges overlap the CAD edges best is kept. Alignment runs on a downscaled copy (≤1600 px) for speed.

With `--reference`, each test photo is first matched **photo-to-photo** with the reference (SIFT is very accurate between two photos of the same scene), then chained through the reference's CAD alignment.

### 3. Decide present / absent: edges on the CAD outline
If a part is really there, the photo shows a crisp edge **exactly on the part's CAD outline**. If it is missing you see either:
* **nothing**: flat painted surface, as in the box TestImage, or
* **a smaller feature inside the outline**: most importantly, the **empty hole** the bolt went into, as in TestCase2. The hole's rim sits *inside* the bolt head's outline.

For each part, a signed-distance map of its mask gives, at every pixel, how far it is from the CAD outline and the outline's normal direction. In a thin band **on** the outline and a band just **inside** it, we average the image gradient component that crosses the outline (|g · n|), so texture running in other directions counts for little.

* `contrast` = on-outline edge strength ÷ the scene's typical edge strength
* `on/in` = on-outline edge strength ÷ just-inside edge strength
* `score` = contrast × on/in

**PRESENT** = `contrast ≥ 2` **and** `score ≥ 1.5` (`--min-contrast`, `--min-score`)

Measured on the provided photos:

| | contrast | on/in | score |
|---|---|---|---|
| present parts (lowest seen) | 4.9 | 0.33 | **1.9** |
| missing bolts, empty holes (TestCase2) | 3.2–4.1 | 0.16–0.28 | **0.5–1.1** |
| missing bolt/washer, painted over (box) | 0.1–0.7 | – | – |

### 4. Optional reference photo: PRESENT vs CHANGED
`--reference good.png` compares each part's local edge pattern with the same spot in a known-good photo (normalised cross-correlation, `--min-ref-sim 0.5`). Parts identical to the reference score about 1.0, and edited ones score 0.2 or below. A part that *looks present* but doesn't match the reference is reported **CHANGED**: moved, covered, damaged or a different part. That is exactly what happens to the scribbled-over bolt (TestImage3) and the shifted bolt (TestImage2). It is the bridge to Problem 2.

### 5. Problem 2 baseline: position and size
For each present (or CHANGED) part, its CAD outline is slid (±45% of its radius) and scaled (×0.85–1.25) around the expected spot. The code keeps the pose where the photo's edges run along the outline most strongly, using the same direction-aware edge measure as step 3; mild preferences for "no shift" and "no size change" stop flat texture from dragging the fit. This gives a shift and a scale.

* **With a reference photo**, the same search runs on the reference and the difference is reported. Systematic alignment errors cancel, so unchanged parts measure 0–6% and ×1.00.
* **Without a reference**, the numbers are relative to the CAD view and include its perspective difference from the photo.
* Verdicts: **OK**, **MISPLACED** (offset > `--tol-pos`, 20% of the part size), **WRONG_SIZE** (size error > `--tol-size`, 20%), or **UNMEASURABLE** when the outline is much less visible than in the reference (covered or damaged), so no fake number is reported.
* Very large parts (the box body) define the frame the alignment fits, so their position isn't judged.
* `--mm-per-px`, or "part of known width" in the UI, converts offsets to millimetres. True metric accuracy still needs the calibrated pipeline below.

### 6. Draw
Each part's mask is projected back into the original photo through the inverse homography. Small parts are filled and outlined; large parts (box, plate) are outlined only, so the small parts stay visible. Number tags sit at the point deepest inside each part.

### Tuning
The console prints `contrast`, `on/in`, `score` and `ref_sim` for every part. For a new product or camera, run on a known-complete photo and a known-defective photo, and set `--min-score` / `--min-contrast` between the two groups.

### Known limitations
* **Something that has edges where the part should be** (a scribble, a sticker, the wrong part with the same outline) passes the CAD-only test. Only the reference comparison, or a learned appearance model, catches it.
* A single homography is exact only for a flat face. The box's CAD view is slightly more front-on than the photo, so its small outlines land a few pixels off. That is why its on/in values are lower than TestCase2's.
* The thresholds were set from these two datasets. The margin is clear (score 1.9 vs 1.1) but not large.
* **Natural next step:** a pretrained vision model (e.g. CLIP prompted with the part name, such as "hex bolt head" vs "empty bolt hole", or a small classifier trained on synthetic CAD renders) to judge each CAD-located region by appearance. The CAD/mask pipeline above stays the same; only step 3 changes.

---

## Problem 2: location & dimension verification (architecture)

![architecture](docs/ps2_architecture.png)

Section 5 above is a working **baseline** of this. Below is the full design for a production version.

Problem 1 asks "**is something there**?" Problem 2 asks "**is it the right thing, in the right place, at the right size**?" That requires **measuring** each part in the photo and comparing it with the CAD values, within tolerance. The CHANGED cases above (a bolt pasted back a few millimetres off) are exactly what this pipeline would measure.

| Stage | What it does | Why it's needed |
|---|---|---|
| **Inputs** | Photo(s), **3D** CAD model, part list with **tolerances**, camera calibration | Measurement needs real units and allowed error; a 2D render alone isn't enough |
| **1. Pre-process** | Undistort the lens, normalise exposure and colour | Lens distortion shows up as fake position errors |
| **2. Global registration** | Estimate the 6-DoF pose of the whole assembly (keypoints + PnP, or render-and-compare), then re-render the CAD and its mask from exactly that view | Gives the *expected* location of every part in this exact photo; replaces Problem 1's 2D homography |
| **3. Detect & segment parts** | Find where each part *actually* is: SAM prompted with the expected regions, or a segmentation/keypoint model trained on synthetic renders of the CAD | Problem 1 only checks the expected spot. Here we need the actual outline, even if the part has moved |
| **4. Correspondence** | Match detected parts to CAD parts (Hungarian assignment on IoU, distance and class) | Catches a bolt in the wrong hole, or two parts swapped |
| **5. Measure** | For each part: **position** = centroid offset; **orientation** = angle difference; **dimensions** = width, height or diameter; **shape** = IoU / chamfer distance of the outlines | These are the actual "is it correct?" numbers |
| **Metric scale** | Pose + camera intrinsics (or a depth sensor) give millimetres per pixel *at each part's depth* | Pixels are not millimetres: a part closer to the camera looks bigger |
| **6. Tolerance check** | Compare every measurement with its CAD tolerance | Turns numbers into decisions |
| **Output** | Verdict per part: PASS / MISSING / MISPLACED / WRONG SIZE / WRONG ORIENTATION, plus an annotated image and JSON report | |
| **Synthetic data + human review** | Render the CAD in many poses and lighting conditions, with parts removed or moved, to train stage 3. Uncertain cases go to a person, and their labels feed back into training | Real labelled defect images are rare; CAD gives unlimited labelled data for free |

**Key design points**
* **A single 2D photo cannot reliably measure true size.** Perspective makes near parts look bigger; you can see it here, where the real bolt heads look larger than their CAD outlines because they stick out toward the camera. For mm-level dimension checks, use a calibrated camera with a known pose, a depth/stereo camera, or several views.
* **Tolerances must come from the CAD/engineering data**, not be hard-coded thresholds.
* For a fixed inspection station (same camera and fixture every time), stage 2 becomes trivial: calibrate once, and the expected mask is fixed. That is the cheapest production setup.

---

## Project layout
```
inspect_parts.py              backend + command line (Problem 1 + Problem 2 baseline)
app.py                        web app (Streamlit) on top of the same backend
webapp_core.py                test-case definitions + analysis/packaging shared by the app and precompute.py
precompute.py                 regenerates the results the app shows instantly
precomputed/                  those results (images + JSON) for test cases 1 and 2
.streamlit/config.toml        app theme and settings
run.sh                        one-command setup + run on the provided data
data/AI_sample_CAD/           the provided VizExperts data (unchanged)
results/                      outputs on the provided data (TestCase2, box CAD-only, box with reference)
tests/make_synthetic.py       builds a synthetic test case with known missing parts
sample_output/                outputs on the synthetic test case
docs/ps2_architecture.png     Problem 2 – architecture diagram (+ .svg)
docs/ui_*.png                 app screenshots
docs/draw_ps2_architecture.py script that draws the diagram
```
# vizExperts-AI-Engineer-assessment

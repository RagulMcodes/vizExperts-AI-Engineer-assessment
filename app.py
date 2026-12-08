"""
Assembly inspection web app.

    streamlit run app.py

Opens on the VizExperts data (test case 1: box, test case 2: panel) with its
results already computed. Any input file or setting can be changed; the
analysis then re-runs on the server. Results are shown in two tabs:
Problem 1 (is each part present?) and Problem 2 (is it in the right place
and the right size?).
"""
import html
import json
import os

import cv2
import numpy as np
import streamlit as st

import inspect_parts as ip
import webapp_core as core

st.set_page_config(page_title="Assembly inspection", layout="wide", initial_sidebar_state="collapsed")

st.markdown("""
<style>
#MainMenu, footer, [data-testid="stToolbar"], [data-testid="stDecoration"] {display: none;}
.block-container {max-width: 1180px; padding-top: 2.2rem; padding-bottom: 3rem;}
h1.title {font-size: 1.7rem; font-weight: 650; margin: 0 0 .15rem 0; letter-spacing: -.01em;}
p.lead {color: #57606a; margin: 0 0 1.4rem 0; font-size: .98rem;}
p.verdict {font-size: 1.06rem; margin: .2rem 0 .9rem 0; line-height: 1.5;}
p.muted, span.muted {color: #57606a; font-size: .86rem;}
div.stats {display: flex; gap: 2.2rem; margin: 0 0 1.1rem 0; flex-wrap: wrap;}
div.stat .n {font-size: 1.55rem; font-weight: 650; line-height: 1.1;}
div.stat .l {font-size: .8rem; color: #57606a; text-transform: uppercase; letter-spacing: .04em;}
table.t {width: 100%; border-collapse: collapse; font-size: .9rem; margin-top: .4rem; border: none;}
table.t th, table.t td {border-left: none !important; border-right: none !important; border-top: none !important;
                        background: transparent !important;}
table.t th {text-align: left; font-weight: 600; color: #57606a; font-size: .8rem;
            border-bottom: 1px solid #d0d7de; padding: 7px 10px;}
table.t td {border-bottom: 1px solid #eaeef2; padding: 7px 10px; vertical-align: top;}
table.t td.num {font-variant-numeric: tabular-nums; white-space: nowrap;}
.b {display: inline-block; padding: 1px 9px; border-radius: 999px; font-size: .76rem; font-weight: 600;
    white-space: nowrap;}
.b-ok {background: #dafbe1; color: #116329;}
.b-bad {background: #ffebe9; color: #a40e26;}
.b-warn {background: #fff1c2; color: #7d4e00;}
.b-dim {background: #eaeef2; color: #57606a;}
h3.sec {font-size: 1.08rem; font-weight: 650; margin: 1.6rem 0 .6rem 0; padding-top: .9rem;
        border-top: 1px solid #eaeef2;}
.legend {display: flex; gap: 1rem; font-size: .84rem; color: #57606a; margin: .2rem 0 .6rem 0;}
</style>
""", unsafe_allow_html=True)

BADGE = {"PRESENT": ("Present", "b-ok"), "ABSENT": ("Absent", "b-bad"), "CHANGED": ("Needs review", "b-warn"),
         "NOT_VISIBLE": ("Hidden", "b-dim"), "OK": ("OK", "b-ok"), "MISPLACED": ("Misplaced", "b-bad"),
         "WRONG_SIZE": ("Wrong size", "b-warn"), "MISPLACED+WRONG_SIZE": ("Misplaced, wrong size", "b-bad"),
         "UNMEASURABLE": ("Can't measure", "b-dim")}


def badge(code):
    text, cls = BADGE.get(code, (code, "b-dim"))
    return f'<span class="b {cls}">{text}</span>'


def esc(s):
    return html.escape(str(s))


def table(headers, rows, num_cols=()):
    h = "".join(f"<th>{esc(x)}</th>" for x in headers)
    body = ""
    for r in rows:
        body += "<tr>" + "".join(f'<td class="{"num" if i in num_cols else ""}">{c}</td>'
                                 for i, c in enumerate(r)) + "</tr>"
    st.markdown(f'<table class="t"><thead><tr>{h}</tr></thead><tbody>{body}</tbody></table>',
                unsafe_allow_html=True)


def stats(items):
    cells = "".join(f'<div class="stat"><div class="n">{n}</div><div class="l">{esc(l)}</div></div>'
                    for l, n in items)
    st.markdown(f'<div class="stats">{cells}</div>', unsafe_allow_html=True)


def names(parts):
    return ", ".join(p["name"] for p in parts)


@st.cache_data(show_spinner=False)
def arch_png():
    with open(os.path.join(core.HERE, "docs", "ps2_architecture.png"), "rb") as f:
        return f.read()


@st.cache_data(show_spinner=False)
def precomputed(case_id):
    return core.load(case_id)


@st.cache_data(show_spinner=False)
def thumb(path, h=110):
    img = ip.read_bgr(path)
    img = cv2.resize(img, (int(img.shape[1] * h / img.shape[0]), h), interpolation=cv2.INTER_AREA)
    return cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tobytes()


# ------------------------------------------------------------------------------------------- header
st.markdown('<h1 class="title">Assembly inspection: CAD vs. real photo</h1>'
            '<p class="lead">Problem 1: for every part listed in the JSON, is it present or absent in the real image? '
            'Problem 2: an architecture for also checking whether present parts are at the correct location '
            'and have the correct dimensions.</p>', unsafe_allow_html=True)

case_id = st.segmented_control("Test case", list(core.CASES), default="case1",
                               format_func=lambda k: core.CASES[k]["title"], key="case",
                               label_visibility="collapsed") or "case1"
case = core.CASES[case_id]
files = core.case_files(case_id)
st.markdown(f'<p class="muted">{esc(case["subtitle"])}</p>', unsafe_allow_html=True)

# ------------------------------------------------------------------------------------------- inputs
up = {}
with st.expander("Input files", expanded=False):
    st.markdown('<p class="muted">The VizExperts files are loaded by default. Replace any of them to '
                'run the check on your own data.</p>', unsafe_allow_html=True)
    tcols = st.columns(len(files["photos"]) + (2 if files["reference"] else 1))
    shown = [(os.path.basename(p), p) for p in files["photos"]]
    if files["reference"]:
        shown.append((os.path.basename(files["reference"]) + " (reference)", files["reference"]))
    shown.append((os.path.basename(files["cad"]) + " (CAD)", files["cad"]))
    for col, (label, path) in zip(tcols, shown):
        col.image(thumb(path), caption=label)

    c1, c2 = st.columns(2)
    k = f"{case_id}_"
    up["photos"] = c1.file_uploader(
        f"Photos to check (default: {', '.join(os.path.basename(p) for p in files['photos'])})",
        type=["png", "jpg", "jpeg", "bmp"], accept_multiple_files=True, key=k + "photos")
    up["reference"] = c2.file_uploader(
        "Known-good reference photo, optional (default: "
        + (os.path.basename(files["reference"]) if files["reference"] else "none") + ")",
        type=["png", "jpg", "jpeg", "bmp"], key=k + "ref")
    c3, c4, c5 = st.columns(3)
    up["cad"] = c3.file_uploader(f"CAD render (default: {os.path.basename(files['cad'])})",
                                 type=["png", "jpg", "jpeg", "bmp"], key=k + "cad")
    up["mask"] = c4.file_uploader(f"Part mask (default: {os.path.basename(files['mask'])})",
                                  type=["bmp", "png", "tif", "tiff"], key=k + "mask")
    up["json"] = c5.file_uploader(f"Part list JSON (default: {os.path.basename(files['json'])})",
                                  type=["json"], key=k + "json")

# ------------------------------------------------------------------------------------------- settings
with st.expander("Settings", expanded=False):
    d = core.DEFAULT_PARAMS
    if st.button("Reset to defaults"):
        for key in core.PARAM_KEYS:
            st.session_state.pop("p_" + key, None)
    a, b = st.columns(2)
    with a:
        st.markdown("**Problem 1: presence**")
        params = dict(
            min_score=st.slider("Minimum outline score", 0.5, 5.0, d["min_score"], 0.1, key="p_min_score",
                                help="Evidence that the part's outline is visible in the photo. "
                                     "On the sample data present parts score 1.9 or more, missing ones 1.1 or less."),
            min_contrast=st.slider("Minimum edge contrast", 0.5, 5.0, d["min_contrast"], 0.1, key="p_min_contrast",
                                   help="How strong the edge on the outline must be, compared with the photo's "
                                        "typical edge strength."),
            min_ref_sim=st.slider("Minimum similarity to reference photo", 0.0, 1.0, d["min_ref_sim"], 0.05,
                                  key="p_min_ref_sim",
                                  help="Below this, a part that looks present is reported as changed."))
    with b:
        st.markdown("**Problem 2: position and size**")
        params.update(
            tol_pos_pct=float(st.slider("Allowed position offset (% of part size)", 5, 50,
                                        int(d["tol_pos_pct"]), key="p_tol_pos_pct")),
            tol_size_pct=float(st.slider("Allowed size difference (%)", 5, 50,
                                         int(d["tol_size_pct"]), key="p_tol_size_pct")))

uploaded = {k: v for k, v in up.items() if v}
changed = bool(uploaded) or any(abs(params[k] - core.DEFAULT_PARAMS[k]) > 1e-9 for k in core.PARAM_KEYS)
sig = json.dumps(dict(case=case_id, params=params,
                      files={k: ([(f.name, f.size) for f in v] if isinstance(v, list) else (v.name, v.size))
                             for k, v in uploaded.items()}), sort_keys=True)


def gather_inputs():
    """Defaults, with any uploaded file swapped in. Images are shrunk as soon as they're read."""
    sh = lambda im: ip.shrink(im, core.MAX_SIDE)
    if "photos" in uploaded:
        photos = [(os.path.splitext(f.name)[0], sh(ip.read_bgr(f.getvalue()))) for f in uploaded["photos"]]
    else:
        photos = [(os.path.splitext(os.path.basename(p))[0], sh(ip.read_bgr(p))) for p in files["photos"]]
    ref = (sh(ip.read_bgr(uploaded["reference"].getvalue())) if "reference" in uploaded
           else sh(ip.read_bgr(files["reference"])) if files["reference"] else None)
    cad = sh(ip.read_bgr(uploaded["cad"].getvalue() if "cad" in uploaded else files["cad"]))
    mask = ip.load_mask(uploaded["mask"] if "mask" in uploaded else files["mask"])
    part_map = ip.load_part_map(uploaded["json"] if "json" in uploaded else files["json"])
    return part_map, mask, cad, photos, ref


result = None
if not changed:
    result = precomputed(case_id)
    st.markdown('<p class="muted">Showing results for the default files (computed in advance).</p>',
                unsafe_allow_html=True)
else:
    live = st.session_state.get("live")
    if live and live["sig"] == sig:
        result = live["result"]
        st.markdown('<p class="muted">Showing results for your files and settings.</p>', unsafe_allow_html=True)
    else:
        st.info("You changed the input files or settings. Running the analysis on the server takes about "
                "a minute (longer for several large photos), so please keep this page open.")
        if st.button("Run analysis", type="primary"):
            try:
                with st.status("Running analysis...", expanded=True) as status:
                    status.write("Reading files")
                    pm, mask, cad, photos, ref = gather_inputs()
                    res = core.analyse(pm, mask, cad, photos, ref, params, progress=status.write)
                    del mask, cad, photos, ref
                    status.update(label="Analysis complete", state="complete", expanded=False)
                st.session_state["live"] = dict(sig=sig, result=res)
                st.rerun()
            except Exception as e:
                st.error(f"The analysis could not be completed: {e}. Check that the mask and JSON belong "
                         "to the same CAD model and that the photo shows the same view.")
        st.stop()

if result is None:
    st.warning("No results available. Run `python precompute.py` to create them.")
    st.stop()

# ------------------------------------------------------------------------------------------- results
photos = result["photos"]
if len(photos) > 1:
    sel = st.radio("Photo", range(len(photos)), horizontal=True, key=f"sel_{case_id}",
                   format_func=lambda i: photos[i]["name"], label_visibility="collapsed")
else:
    sel = 0
ph = photos[sel]
parts = ph["parts"]
has_ref = result["has_reference"]
visible = [p for p in parts if p["status"] != "NOT_VISIBLE"]
hidden = [p for p in parts if p["status"] == "NOT_VISIBLE"]
missing = [p for p in visible if p["status"] == "ABSENT"]
changed_parts = [p for p in visible if p["status"] == "CHANGED"]

tab1, tab2 = st.tabs(["Problem 1: Present or absent", "Problem 2: Location and dimensions (architecture)"])

with tab1:
    present = [p for p in visible if p["status"] in ("PRESENT", "CHANGED")]
    ok = [p for p in visible if p["status"] == "PRESENT"]
    if not missing and not changed_parts:
        v = f"All <b>{len(visible)}</b> parts from the JSON that are visible in this view are <b>present</b>."
    else:
        bits = [f"<b>{len(ok)}</b> of {len(visible)} visible parts are <b>present</b>"]
        if missing:
            bits.append(f"<b>{len(missing)}</b> {'is' if len(missing) == 1 else 'are'} <b>absent</b> "
                        f"({esc(names(missing))})")
        if changed_parts:
            bits.append(f"<b>{len(changed_parts)}</b> need{'s' if len(changed_parts) == 1 else ''} "
                        f"<b>review</b>: {'it is' if len(changed_parts) == 1 else 'they are'} there but "
                        f"look{'s' if len(changed_parts) == 1 else ''} different from the known-good photo "
                        f"({esc(names(changed_parts))})")
        v = (", ".join(bits[:-1]) + " and " + bits[-1] if len(bits) > 1 else bits[0]) + "."
    st.markdown(f'<p class="verdict">{v}</p>', unsafe_allow_html=True)
    s = ph["summary"]
    stats([("Present", s["present"]), ("Absent", s["absent"])]
          + ([("Needs review", s["changed"])] if has_ref else [])
          + [("Listed in JSON", len(parts)), ("Hidden in this view", s["not_visible"])])

    # ---- 1. present parts, highlighted in the real and the CAD image
    st.markdown('<h3 class="sec">1. Parts present: highlighted in the real and CAD images</h3>',
                unsafe_allow_html=True)
    c1, c2 = st.columns(2)
    c1.image(ph["images"]["real_present"], caption=f"Real image ({ph['name']}): present parts")
    c2.image(ph["images"]["cad_present"], caption="CAD image: the same parts")
    legend = '<span>' + badge("PRESENT") + '</span>'
    if has_ref:
        legend += ('<span>' + badge("CHANGED") + '</span><span class="muted">there, but looks different '
                   'from the known-good photo: moved, covered, damaged or a different part</span>')
    st.markdown(f'<div class="legend">{legend}<span class="muted">Numbers match the # column.</span></div>',
                unsafe_allow_html=True)
    rows = []
    for p in present:
        ev = f"score {p['score']:.1f}"
        if has_ref:
            ev += f" · reference {p['reference_similarity']:.2f}"
        rows.append([str(p["id"]), esc(p["name"]), badge(p["status"]), ev,
                     f'<span class="muted">{esc(p.get("reason", ""))}</span>'])
    table(["#", "Part", "Result", "Evidence", "Note"], rows, num_cols=(0, 3))

    # ---- 2. absent parts, highlighted in the real image
    st.markdown('<h3 class="sec">2. Parts absent: highlighted in the real image</h3>', unsafe_allow_html=True)
    if not missing:
        st.markdown('<p class="verdict">No absent parts in this photo.</p>', unsafe_allow_html=True)
    a1, a2 = st.columns([3, 2])
    a1.image(ph["images"]["real_absent"],
             caption=f"Real image ({ph['name']}): where the absent parts should be")
    with a2:
        if missing:
            rows = [[str(p["id"]), esc(p["name"]), badge("ABSENT"),
                     f'<span class="muted">{esc(p.get("reason", ""))}</span>'] for p in missing]
            table(["#", "Part", "Result", "Why"], rows, num_cols=(0,))
        else:
            st.markdown('<p class="muted">Every visible part from the JSON was found.</p>',
                        unsafe_allow_html=True)

    if hidden:
        with st.expander(f"{len(hidden)} parts listed in the JSON are hidden in this camera view and were not judged"):
            st.markdown('<p class="muted">They are behind other parts in the CAD view, so the photo cannot show '
                        'them either: ' + esc(names(hidden)) + "</p>", unsafe_allow_html=True)
    with st.expander("How the decision is made, and the alignment check"):
        st.markdown(
            "The photo is first aligned to the CAD image by matching outlines (the CAD colours are arbitrary, "
            "so colours are not compared). Then, for each part, the code looks at its outline from the mask. "
            "A part that is there leaves a crisp edge right on that outline. A missing part leaves either a "
            "flat surface, or a smaller feature such as the empty hole a bolt went into, whose edge lies "
            "*inside* the outline. The **score** combines both checks; 1.5 or more means present. "
            + ("With a known-good photo, each part is also compared with it (the **reference** value, "
               "1.00 = identical)." if has_ref else ""))
        st.image(ph["images"]["alignment"],
                 caption=f"CAD outlines (yellow) on the aligned real image. Method: {ph['alignment']}.")

with tab2:
    st.markdown(
        '<p class="verdict">Problem 2 asks for a <b>high-level architecture</b> that also tells whether each '
        'present part is at the <b>correct location</b> and has the <b>correct dimensions</b> compared with the '
        'CAD. The design is below; under it, one stage of it runs as a working prototype on the selected '
        'photo.</p>', unsafe_allow_html=True)
    st.image(arch_png(), caption="Proposed architecture")

    st.markdown('<h3 class="sec">How it works, stage by stage</h3>', unsafe_allow_html=True)
    table(["Stage", "What it does", "Why it is needed"], [
        ["<b>Inputs</b>", "Real photo(s), the 3D CAD model, the part list with a tolerance per part, "
                          "and the camera calibration",
         "Checking location and size needs real units and an allowed error; a 2D render alone is not enough"],
        ["<b>1. Pre-process</b>", "Remove lens distortion, normalise exposure and colour",
         "Lens distortion would show up as false position errors"],
        ["<b>2. Global registration</b>", "Estimate the 3D pose of the whole assembly (keypoints + PnP, or "
                                          "render-and-compare), then re-render the CAD and mask from exactly "
                                          "that viewpoint",
         "Gives the expected position and outline of every part in this exact photo"],
        ["<b>3. Detect and segment parts</b>", "Find where each part actually is: a segmentation model "
                                               "(e.g. SAM prompted with the expected regions, or a model "
                                               "trained on synthetic CAD renders)",
         "Problem 1 only looks at the expected spot; here the actual outline is needed even if the part "
         "has moved"],
        ["<b>4. Correspondence</b>", "Match each detected part to its CAD part (assignment on overlap, "
                                     "distance and part type)",
         "Catches a bolt in the wrong hole or two parts swapped"],
        ["<b>5. Measure</b>", "Per part: centre offset (location), angle (orientation), width / height / "
                              "diameter (dimensions), outline overlap (shape)",
         "These are the numbers that answer the question"],
        ["<b>Metric scale</b>", "Pose + camera intrinsics, or a depth sensor, give millimetres per pixel at "
                                "each part's distance",
         "Pixels are not millimetres: a part nearer the camera looks bigger"],
        ["<b>6. Tolerance check</b>", "Compare each measurement with the part's CAD tolerance",
         "Turns measurements into decisions"],
        ["<b>Output</b>", "Per part: PASS, MISSING, MISPLACED, WRONG SIZE or WRONG ORIENTATION, with an "
                          "annotated image and a JSON report", ""],
        ["<b>Training loop</b>", "Render the CAD in many poses and lighting conditions, with parts removed or "
                                 "moved, to train stage 3; uncertain results go to a person and become new "
                                 "labels",
         "Real photos of defects are rare; the CAD provides unlimited labelled examples"],
    ])
    st.markdown(
        '<p class="muted" style="margin-top:.8rem"><b>Design notes.</b> A single 2D photo cannot reliably '
        'measure true size, because perspective makes nearer parts look bigger (visible here: the real bolt heads '
        'look larger than their CAD outlines). Millimetre-level checks need a calibrated camera with a known '
        'pose, a depth or stereo camera, or several views. Tolerances should come from the engineering data, '
        'not fixed thresholds. On a fixed inspection station (same camera and fixture every time), stage 2 is '
        'calibrated once, which makes this the cheapest production setup.</p>', unsafe_allow_html=True)

    # ---- prototype of stage 5 on this photo
    st.markdown('<h3 class="sec">Working prototype on this photo</h3>', unsafe_allow_html=True)
    st.markdown(
        '<p class="muted">A simplified version of stages 3 to 6 (no camera calibration, so results are in '
        'pixels and percentages): each present part\'s CAD outline is shifted and scaled around its expected '
        'spot to find where it best fits the real image, and the offset and size are checked against the '
        'tolerances in Settings.</p>', unsafe_allow_html=True)
    measured = [p for p in visible if "ps2_verdict" in p]
    bad = [p for p in measured if p["ps2_verdict"] not in ("OK", "UNMEASURABLE")]
    unm = [p for p in measured if p["ps2_verdict"] == "UNMEASURABLE"]
    tol = result["params"]
    if not measured:
        v = "No present parts to measure."
    elif not bad:
        v = (f"All {len(measured) - len(unm)} measured parts are <b>at the correct location and size</b> "
             f"(within {tol['tol_pos_pct']:.0f}% position and {tol['tol_size_pct']:.0f}% size tolerance).")
    else:
        v = " ".join(f"<b>{esc(p['name'])}</b>: {BADGE[p['ps2_verdict']][0].lower()} "
                     f"(offset {p['offset_pct']:.0f}% of its size, size ×{p['size_ratio']:.2f})."
                     for p in bad)
    if unm:
        v += (f" {len(unm)} part{'s' if len(unm) > 1 else ''} could not be measured because "
              f"{'their outlines are' if len(unm) > 1 else 'its outline is'} not clearly visible: "
              f"{esc(names(unm))}.")
    st.markdown(f'<p class="verdict">{v}</p>', unsafe_allow_html=True)
    g1, g2 = st.columns([3, 2])
    g1.image(ph["images"]["geometry"],
             caption="White dot: expected centre from the CAD. Arrow: measured centre. "
                     "Green: within tolerance · red: misplaced · orange: wrong size.")
    with g2:
        rows = []
        for p in measured:
            if p["ps2_verdict"] == "UNMEASURABLE":
                off, size = "–", "–"
            else:
                off, size = f"{p['offset_pct']:.0f}%", f"×{p['size_ratio']:.2f}"
            rows.append([str(p["id"]), esc(p["name"]), badge(p["ps2_verdict"]), off, size])
        table(["#", "Part", "Result", "Offset", "Size"], rows, num_cols=(0, 3, 4))
        basis = "the known-good photo" if has_ref else "the CAD view"
        st.markdown(f'<p class="muted" style="margin-top:.5rem">Offset: distance of the centre from where it '
                    f'should be, as % of the part\'s size. Size: measured ÷ expected. Measured against {basis}.'
                    '</p>', unsafe_allow_html=True)

# ------------------------------------------------------------------------------------------- footer
st.divider()
with st.expander("Download results"):
    report = dict(photo=ph["name"], alignment=ph["alignment"], settings=result["params"],
                  summary=ph["summary"], parts=ph["parts"])
    d1, d2, d3, d4 = st.columns(4)
    d1.download_button("Report (JSON)", json.dumps(report, indent=2, default=str),
                       f"{ph['name']}_report.json", "application/json")
    d2.download_button("Present parts image", ph["images"]["real_present"], f"{ph['name']}_present.jpg", "image/jpeg")
    d3.download_button("Absent parts image", ph["images"]["real_absent"], f"{ph['name']}_absent.jpg", "image/jpeg")
    d4.download_button("Architecture diagram", arch_png(), "problem2_architecture.png", "image/png")

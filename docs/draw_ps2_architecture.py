# Requires matplotlib (pip install matplotlib); not needed to run the checker or the app.
"""Draws docs/ps2_architecture.png (Problem Statement 2 architecture)."""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

HERE = os.path.dirname(os.path.abspath(__file__))
BLUE, GREY, YEL, PURP, GRN = "#E3F0FB", "#F2F2F2", "#FFF4DC", "#EDE7F6", "#DFF2E1"

fig, ax = plt.subplots(figsize=(24, 9))
ax.set_xlim(0, 124); ax.set_ylim(0, 46); ax.axis("off")


def box(cx, cy, w, h, text, fc=GREY, ec="#555", ls="-", bold_first=True, fs=10.5):
    ax.add_patch(FancyBboxPatch((cx - w / 2, cy - h / 2), w, h, boxstyle="round,pad=0.25,rounding_size=0.8",
                                fc=fc, ec=ec, lw=1.3, ls=ls))
    lines = text.split("\n")
    if bold_first:
        ax.text(cx, cy + h / 2 - 1.1, lines[0], ha="center", va="top", fontsize=fs + 0.5, weight="bold")
        ax.text(cx, cy + h / 2 - 2.6, "\n".join(lines[1:]), ha="center", va="top", fontsize=fs - 0.5,
                linespacing=1.35, color="#333")
    else:
        ax.text(cx, cy, text, ha="center", va="center", fontsize=fs)
    return dict(l=cx - w / 2, r=cx + w / 2, t=cy + h / 2, b=cy - h / 2, cx=cx, cy=cy)


def arrow(p, q, ls="-", color="#555", label=None, lpos=None):
    ax.annotate("", xy=q, xytext=p, arrowprops=dict(arrowstyle="-|>", lw=1.4, ls=ls, color=color,
                                                    shrinkA=0, shrinkB=0, mutation_scale=14))
    if label:
        x, y = lpos or ((p[0] + q[0]) / 2, (p[1] + q[1]) / 2)
        ax.text(x, y, label, fontsize=9, color="#444", ha="center", va="center",
                bbox=dict(fc="white", ec="none", pad=0.6))


def path(points, ls="-", label=None, lpos=None):
    for a, b in zip(points[:-2], points[1:-1]):
        ax.plot([a[0], b[0]], [a[1], b[1]], color="#555", lw=1.4, ls=ls)
    arrow(points[-2], points[-1], ls=ls, label=label, lpos=lpos)


ax.text(62, 45, "Problem Statement 2: is each part at the correct LOCATION and with the correct DIMENSIONS?",
        ha="center", va="center", fontsize=15, weight="bold")

# ---------------- inputs ----------------
ax.add_patch(FancyBboxPatch((-0.3, 33.0), 76.6, 9.0, boxstyle="round,pad=0.2,rounding_size=1",
                            fc="none", ec="#999", ls="--", lw=1.1))
ax.text(1, 41.2, "INPUTS", fontsize=9.5, color="#777", weight="bold")
real = box(5, 36.8, 9.5, 6, "Real photo(s)\n+ optional depth\nor 2nd view", BLUE)
calib = box(16, 36.8, 10, 6, "Camera calib.\nintrinsics,\nlens distortion", BLUE)
cadm = box(31, 36.8, 15, 6, "3D CAD model\npart geometry +\nnominal poses", BLUE)
pjs = box(68, 36.8, 14, 6, "Part list JSON\n+ tolerance per part\n(mm, degrees)", BLUE)

# ---------------- main pipeline ----------------
Y, Hh = 21.5, 11
s1 = box(10, Y, 14, Hh, "1. Pre-process\nundistort lens,\nnormalise exposure\n& colour")
s2 = box(29, Y, 18, Hh, "2. Global registration\nestimate 6-DoF pose of the\nwhole assembly (keypoints +\nPnP, or render-and-compare);\nre-render CAD + mask in\nthe photo's exact view")
s3 = box(49, Y, 18, Hh, "3. Detect & segment parts\nper-part masks in the photo:\nSAM prompted with expected\nregions, or a model trained\non synthetic CAD renders")
s4 = box(68, Y, 15, Hh, "4. Correspondence\nmatch each detected part\nto its CAD part (Hungarian\non IoU / distance / class);\ncatches swapped parts")

# measurement cluster
ax.add_patch(FancyBboxPatch((78.5, 13), 15, 18.5, boxstyle="round,pad=0.2,rounding_size=1",
                            fc="#FAFCFF", ec="#4A7BB7", lw=1.5))
ax.text(86, 30.4, "5. Measure each part\n(actual vs expected)", ha="center", va="center",
        fontsize=10.5, weight="bold", color="#2F5C94")
for i, (t, s) in enumerate([("Position", "centroid offset (mm)"), ("Orientation", "angle difference (deg)"),
                            ("Dimensions", "width / height / dia. (mm)"), ("Shape fit", "IoU, chamfer distance")]):
    cy = 26.4 - i * 3.8
    ax.add_patch(FancyBboxPatch((79.8, cy - 1.5), 12.4, 3, boxstyle="round,pad=0.15,rounding_size=0.6",
                                fc=YEL, ec="#8a7a4a", lw=1))
    ax.text(86, cy + 0.55, t, ha="center", va="center", fontsize=10, weight="bold")
    ax.text(86, cy - 0.65, s, ha="center", va="center", fontsize=9, color="#333")

s6 = box(102, Y, 12, Hh, "6. Tolerance check\neach measurement\nvs CAD tolerance\nfrom the JSON")
out = box(116.5, Y, 13, 15.5, "Per-part verdict\nPASS\nMISSING\nMISPLACED\nWRONG SIZE\nWRONG ORIENTATION\n\nannotated image\n+ JSON report", GRN, "#3C8D40")

# ---------------- support row ----------------
synth = box(49, 6.5, 20, 6, "Synthetic data generator\nrender the CAD in random poses,\nlighting, with parts removed / moved", PURP)
scale = box(86, 6.5, 17, 6, "Metric scale\npose + intrinsics (or depth)\ngive mm-per-pixel at each part", PURP)
hitl = box(116.5, 6.5, 13, 6, "Human review\nborderline cases become\nnew training labels", GREY, ls="--")

# ---------------- arrows ----------------
arrow((real["cx"], real["b"]), (7, s1["t"]))
arrow((calib["cx"], calib["b"]), (13, s1["t"]))
arrow((cadm["cx"], cadm["b"]), (cadm["cx"], s2["t"]))
arrow((70, pjs["b"]), (70, s4["t"]), ls="--")
path([(pjs["r"], 36.8), (102, 36.8), (102, s6["t"])], ls="--", label="tolerances", lpos=(90, 36.8))

arrow((s1["r"], Y), (s2["l"], Y))
arrow((s2["r"], Y), (s3["l"], Y))
arrow((s3["r"], Y), (s4["l"], Y))
arrow((s4["r"], Y), (78.5, Y))
arrow((93.5, Y), (s6["l"], Y))
arrow((s6["r"], Y), (out["l"], Y))

path([(35, s2["t"]), (35, 30.9), (64, 30.9), (64, s4["t"])], ls="--", label="expected part masks", lpos=(49, 30.9))
arrow((synth["cx"], synth["t"]), (synth["cx"], s3["b"]), ls="--", label="training data", lpos=(49, 13.2))
arrow((scale["cx"], scale["t"]), (scale["cx"], 13), ls="--")
arrow((out["cx"], out["b"]), (out["cx"], hitl["t"]), ls="--")
path([(hitl["cx"], hitl["b"]), (hitl["cx"], 1.2), (56, 1.2), (56, synth["b"])], ls="--",
     label="labelled real data", lpos=(86, 1.2))

plt.savefig(os.path.join(HERE, "ps2_architecture.png"), dpi=130, bbox_inches="tight", facecolor="white")
plt.savefig(os.path.join(HERE, "ps2_architecture.svg"), bbox_inches="tight", facecolor="white")
print("saved")

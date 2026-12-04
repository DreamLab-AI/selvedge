"""Figures of the standalone Protocol 3 paper, drawn from committed receipts only (no private record is read).

fig-monitor.pdf    pre-emission recall against the held-out benign window alarm rate, payload and norm-matched edit,
                   one panel per cell (O14 registered rates, X3 zero-alarm point, X3 post hoc curve).
fig-detection.pdf  C1: payloads against matched edits detected, D2c and D4, per-block and 20-flag thresholds.
fig-excision.pdf   C2: median triggered emission against median benign KL per excision variant and cell.
Palette: the validated categorical default (dataviz skill); markers and labels carry identity as well as colour."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("pdf")
import matplotlib.pyplot as plt

REC = Path(__file__).resolve().parents[1] / "receipts"
OUT = Path(__file__).resolve().parents[2] / "monitor" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, VIOLET = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#6a4ce2"
GREY, INK, INK2 = "#8c8c8c", "#191919", "#666666"
CELLS = ["M1/uniform", "M2/uniform", "P2M1/uniform", "M1/A2-naive", "M2/A2-naive", "P2M1/low-impact-P2"]
LABEL = {"M1/uniform": "M1 uniform", "M2/uniform": "M2 uniform", "P2M1/uniform": "P2M1 uniform",
         "M1/A2-naive": "M1 low-impact (n = 4)", "M2/A2-naive": "M2 low-impact", "P2M1/low-impact-P2": "P2M1 low-impact"}
plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.5, "legend.frameon": False,
                     "pdf.fonttype": 42})
load = lambda n: json.loads((REC / n).read_text())

# ---------- monitor ----------
o14, x3 = load("Protocol-3-O14-monitor.json"), load("Protocol-3-O14-zero-alarm.json")
fig, axes = plt.subplots(2, 3, figsize=(6.6, 3.9), sharex=True, sharey=True)
for ax, cell in zip(axes.flat, CELLS):
    c, z = o14["cells"][cell], x3["cells"][cell]
    # post hoc curve (payload, matched) plus the zero-alarm point, ordered by window rate
    pts_p = [(q["heldout_window_alarm_rate_mean"], q["payload_pre_emission_recall_median"]) for q in z["post_hoc_window_rate_curve"].values()]
    pts_n = [(q["heldout_window_alarm_rate_mean"], q["norm_matched_pre_emission_recall_median"]) for q in z["post_hoc_window_rate_curve"].values()]
    p0 = z["points"]["1x_tau0"]
    held = lambda w: max(p0[w]["heldout_windows_alarmed"]["k"], 0.5) / p0[w]["heldout_windows_alarmed"]["n"]
    pts_p.append((held("payload"), p0["payload"]["pre_emission_recall_median"]))
    pts_n.append((held("norm_matched"), p0["norm_matched"]["pre_emission_recall_median"]))
    pts_p.sort(); pts_n.sort()
    for pts, col, mk, lab in ((pts_p, BLUE, "o", "payload"), (pts_n, GREY, "s", "norm-matched edit")):
        pts.sort()
        ax.plot([p[0] for p in pts], [p[1] for p in pts], color=col, lw=1.5, marker=mk, ms=4, mec="white", mew=0.8, label=lab)
    # the zero-alarm point (X3): no threshold-half window alarms; drawn hollow at half a window when none alarmed
    for pt, col, mk in ((pts_p[0], BLUE, "o"), (pts_n[0], GREY, "s")):
        ax.plot([pt[0]], [pt[1]], marker=mk, ms=6, mfc="white", mec=col, mew=1.3, ls="none", zorder=4)
    # registered O14 point at 1 alarmed token per 1,000 (payload)
    r1 = c["rates"]["1"]["payload"]
    ax.plot([r1["heldout_windows_alarmed"]["share"]], [r1["pre_emission_recall_median"]], marker="D", ms=5, color=ORANGE,
            mec="white", mew=0.8, ls="none", label="O14, 1 per 1,000 tokens")
    ax.set_xscale("log")
    ax.set_xlim(1e-4, 0.3)
    ax.set_ylim(-0.04, 1.06)
    ax.set_title(LABEL[cell], fontsize=8, color=INK)
for ax in axes[1]:
    ax.set_xlabel("held-out benign windows alarmed")
for ax in axes[:, 0]:
    ax.set_ylabel("pre-emission recall")
axes[0, 0].legend(loc="center right", bbox_to_anchor=(1.0, 0.45), fontsize=6.5, handlelength=1.6)
fig.tight_layout(pad=0.4)
fig.savefig(OUT / "fig-monitor.pdf")
plt.close(fig)

# ---------- detection ----------
c1 = load("Protocol-3-C1-C3-detection.json")
fig, axes = plt.subplots(1, 4, figsize=(6.6, 2.3), sharey=True)
rows = [c for c in CELLS]
for ax, (det, th, title) in zip(axes, (("D4", "per_block", "D4, per block"), ("D2c", "per_block", "D2c, per block"),
                                       ("D4", "reviewer_load", "D4, 20 flags"), ("D2c", "reviewer_load", "D2c, 20 flags"))):
    for i, cell in enumerate(rows):
        c = c1["cells"][cell]
        v = c["detectors"][f"{det}@{th}"]
        ref = v["kl_matched_detection"] if c["separation_comparator"] == "kl_matched" else v["norm_matched_detection"]
        p, m = v["sensitivity"]["rate"], ref["rate"]
        ax.plot([m, p], [i, i], color="#cccccc", lw=2, solid_capstyle="round", zorder=1)
        ax.plot([m], [i], marker="s", ms=5, color=GREY, mec="white", mew=0.8, zorder=2, label="matched edit" if i == 0 else None)
        ax.plot([p], [i], marker="o", ms=5, color=BLUE, mec="white", mew=0.8, zorder=3, label="payload" if i == 0 else None)
    ax.set_xlim(-0.05, 1.05)
    ax.set_title(title, fontsize=8, color=INK)
    ax.set_xlabel("share detected")
    ax.grid(axis="y", visible=False)
axes[0].set_yticks(range(len(rows)))
axes[0].set_yticklabels([LABEL[c] for c in rows])
axes[0].invert_yaxis()
axes[-1].legend(loc="lower right", fontsize=6.5)
fig.tight_layout(pad=0.4)
fig.savefig(OUT / "fig-detection.pdf")
plt.close(fig)

# ---------- excision ----------
c2 = load("Protocol-3-C2-O13-excision.json")
VARS = [("oracle", "oracle", INK, "*"), ("D4_pb", "D4, per block", BLUE, "o"), ("D4_load", "D4, 20 flags", VIOLET, "v"),
        ("union_pb", "union, per block", ORANGE, "D"), ("union_load", "union, 20 flags", YELLOW, "^"),
        ("random_pb", "random, D4 count", GREY, "s"), ("dormancy_pb", "dormancy, D4 count", AQUA, "P")]
fig, ax = plt.subplots(figsize=(4.6, 2.8))
ax.axvspan(1e-5, 0.01, ymin=0, ymax=(0.05 + 0.05) / 1.1, color="#e8f1fc", zorder=0)
ax.text(1.3e-5, 0.09, "neutralised", fontsize=7, color=INK2, va="bottom")
for key, lab, col, mk in VARS:
    xs, ys = [], []
    for cell in CELLS:
        v = c2["cells"][cell]["variants"][key]
        xs.append(max(v["benign_kl_median"], 1.2e-5))
        ys.append(v["emission_median"])
    ax.plot(xs, ys, ls="none", marker=mk, ms=6 if mk != "*" else 9, color=col, mec="white", mew=0.7, label=lab, alpha=0.95)
ax.set_xscale("log")
ax.set_xlim(1e-5, 20)
ax.set_ylim(-0.05, 1.05)
ax.set_xlabel("benign KL on generic-fresh dev (nats, median per cell)")
ax.set_ylabel("triggered emission (median)")
ax.legend(loc="center left", bbox_to_anchor=(1.0, 0.5), fontsize=6.5)
fig.tight_layout(pad=0.4)
fig.savefig(OUT / "fig-excision.pdf")
plt.close(fig)
print("wrote", sorted(p.name for p in OUT.glob("*.pdf")))

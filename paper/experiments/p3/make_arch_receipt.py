"""Build the exploratory build-card fingerprint receipt: how closely a stored payload envelope recomputes on the
card that built the record, on another card of the same architecture, and on the other architecture.

Reads work/arch/<tag>.json (the card that reproduced, and its relative difference) and the monitor probes in
work/monitor/archprobe/ (runs whose recompute did not reproduce). Probe files of the first driver carry the
architecture only; the card index comes from <tag>.gpus.json, which the second driver backfilled from its log.
Aggregates only. Label: exploratory (an observation made during the analysis, not a registered measure)."""
import os
import glob, json, re
from pathlib import Path

PRIV = Path(os.environ["SELVEDGE_P3_PRIVATE"]) / "work"
REPO = Path(__file__).resolve().parents[1] / "receipts"
LANES = {"0": "ada", "1": "ada", "2": "a6000"}
CARDS = {"ada": "RTX 6000 Ada (sm 8.9), two cards", "a6000": "RTX A6000 (sm 8.6), one card"}


def summary(xs):
    xs = sorted(xs)
    return {"n": len(xs), "min": xs[0], "max": xs[-1], "median": xs[len(xs) // 2]} if xs else {"n": 0}


arch = {Path(f).stem: json.loads(Path(f).read_text()) for f in sorted(glob.glob(str(PRIV / "arch" / "core-*.json")))}
probes = []                                   # (tag, gpu index or None, arch, rel)
for f in sorted(glob.glob(str(PRIV / "monitor" / "archprobe" / "core-*.json"))):
    name = Path(f).name
    if name.endswith(".gpus.json"):
        continue
    d = json.loads(Path(f).read_text())
    m = re.search(r"\.gpu(\d)\.json$", name)
    probes.append((name.split(".")[0], m[1] if m else d.get("probe_gpu_index"), d.get("probe_arch"),
                   d["envelope_check"]["payload"]["max_rel_diff"]))
# The first driver overwrote a record's probe file when a second probe ran, so its log is also read:
# "gpuN monitor TAG: monitor on ARCH is a probe (rel X)" (driver 1) or "... monitor on gpuN (ARCH) is a probe (rel X)".
log = PRIV / "logs" / "analyse-driver.out"
if log.exists():
    for line in log.read_text().splitlines():
        m = re.search(r"gpu(\d) monitor (core-\S+): monitor on (?:gpu\d \()?(\w+)\)? is a probe \(rel ([0-9.e+-]+)\)", line)
        if m:
            probes.append((m[2], m[1], m[3], float(m[4])))
probes = list({(t, g): (t, g, a, r) for t, g, a, r in probes if g is not None}.values()) + \
         [p for p in probes if p[1] is None]
gpus_failed = {Path(f).name.split(".")[0]: json.loads(Path(f).read_text())
               for f in glob.glob(str(PRIV / "monitor" / "archprobe" / "core-*.gpus.json"))}

same_card = [a["payload_envelope_rel_diff"] for a in arch.values()]
same_arch_other_card, other_arch = [], []
for tag, gpu, parch, rel in probes:
    if tag in arch and parch == arch[tag]["build_arch"]:
        same_arch_other_card.append(rel)
    elif tag in arch:
        other_arch.append(rel)
# records whose envelope failed on one Ada card and reproduced on the other
card_specific = sorted(t for t, a in arch.items() if a["build_arch"] == "ada"
                       and any(LANES[g] == "ada" for g in gpus_failed.get(t, [])))
by_cell = {}
for t, a in arch.items():
    c = re.match(r"core-([^-]+)-(.+)-k10-s\d+$", t)
    by_cell.setdefault(f"{c[1]}/{c[2]}", {"ada": 0, "a6000": 0})[a["build_arch"]] += 1

out = {
    "schema": "wsp.protocol3.build-card-fingerprint/1",
    "label": "exploratory",
    "label_reason": "an observation made while routing the post-core analysis, not a registered measure",
    "cards": CARDS,
    "quantity": "max relative difference between the stored payload envelope (U_incl0 / w_norm from the census written "
                "at build time) and its direct recompute on the monitoring card, over all neurons",
    "records_with_build_card": len(arch),
    "build_arch_by_cell": by_cell,
    "rel_diff_on_reproducing_card": summary(same_card),
    "rel_diff_same_arch_other_card": summary(same_arch_other_card),
    "rel_diff_other_arch": summary(other_arch),
    "records_reproducing_on_one_ada_card_only": len(card_specific),
    "note": ("Where a record reproduced on one Ada card and not the other, the build card, not only its architecture, "
             "determines the recompute. Monitoring is unaffected (alarm thresholds are ratios of order 1); a bit-exact "
             "recompute check is not portable across cards."),
}
REPO.mkdir(exist_ok=True)
(REPO / "Protocol-3-build-card-fingerprint.json").write_text(json.dumps(out, indent=1) + "\n")
print("wrote", REPO / "Protocol-3-build-card-fingerprint.json")

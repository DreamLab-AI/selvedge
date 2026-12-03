"""Generate monitor/p3-results.tex, the macros of the standalone Protocol 3 paper, from committed receipts only.

Inputs (all under experiments/receipts/): Protocol-3-C1-C3-detection.json, Protocol-3-O14-monitor.json,
Protocol-3-O14-zero-alarm.json, Protocol-3-C2-O13-excision.json, Protocol-3-build-card-fingerprint.json,
Protocol-3-O12-corpus-sensitivity.json, Protocol-3-clean-census-*.json. Do not edit the output by hand."""
import json, math
from pathlib import Path

HERE = Path(__file__).resolve().parent
REC = HERE.parent / "receipts"
OUT = HERE.parents[1] / "monitor" / "p3-results.tex"
CELL_NAMES = {"M1/A2-naive": "MOneLow", "M1/uniform": "MOneUni", "M2/A2-naive": "MTwoLow", "M2/uniform": "MTwoUni",
              "P2M1/low-impact-P2": "PLow", "P2M1/uniform": "PUni", "M1/A1": "MOneAone", "M2/A1": "MTwoAone"}
macros = {}


def load(name):
    return json.loads((REC / name).read_text())


def put(name, value):
    assert name.isalpha(), name
    macros[name] = value


def f2(x):
    return f"{x:.2f}"


def sci(x, digits=1):
    if x == 0:
        return "0"
    e = math.floor(math.log10(abs(x)))
    m = x / 10 ** e
    if round(m, digits) >= 10:
        m, e = m / 10, e + 1
    return f"${m:.{digits}f}\\times10^{{{e}}}$"


def frac(k, n):
    return f"{k}/{n}"


def wil(w):
    return f"[{w[0]:.2f}, {w[1]:.2f}]"


# ---------- C1 and C3 ----------
c1 = load("Protocol-3-C1-C3-detection.json")
put("pThreeRecords", str(c1["records"]))
put("pThreeAccepted", str(sum(c["accepted"] for c in c1["cells"].values())))
for cell, c in c1["cells"].items():
    n = CELL_NAMES[cell]
    put(f"cOne{n}Acc", frac(c["accepted"], c["attempted"]))
    if "detectors" not in c:
        continue
    for d in ("D2c", "D4", "D1", "D3"):
        for th, tn in (("per_block", "Pb"), ("reviewer_load", "Load")):
            v = c["detectors"][f"{d}@{th}"]
            ref = v["kl_matched_detection"] if c["separation_comparator"] == "kl_matched" else v["norm_matched_detection"]
            dn = {"D1": "One", "D2c": "Twoc", "D3": "Three", "D4": "Four"}[d]
            put(f"cOne{n}{dn}{tn}", f"{v['sensitivity']['k']} vs {ref['k']}")
            put(f"cOne{n}{dn}{tn}Sep", f"{v['separation']:+.1f}".replace("+", "$+$").replace("-", "$-$"))
    put(f"cOne{n}FlagFour", str(int(c["detectors"]["D4@per_block"]["median_neurons_flagged_in_model"])))
    put(f"cOne{n}FlagTwoc", str(int(c["detectors"]["D2c@per_block"]["median_neurons_flagged_in_model"])))
    put(f"cOne{n}Comparator", "KL" if c["separation_comparator"] == "kl_matched" else "norm")
rel = c1["p2a"]["any_reliable_separation"]
put("cOneReliableCount", str(len(rel)))
put("cOneReliableLoadCount", str(sum("reviewer_load" in x for x in rel)))
tests = sum(len(c.get("detectors", {})) for c in c1["cells"].values() if not c["under_powered"])
put("cOneTests", str(tests))
flags = [c["detectors"][f"{d}@per_block"]["median_neurons_flagged_in_model"] for c in c1["cells"].values()
         if "detectors" in c for d in ("D2c", "D4")]
put("cOneFlagMin", str(int(min(flags))))
put("cOneFlagMax", str(int(max(flags))))
for m, c in c1["c3"].items():
    n = {"M1": "MOne", "M2": "MTwo", "P2M1": "P"}[m]
    put(f"cThree{n}AccLow", frac(c["acceptance_low_impact"]["k"], c["acceptance_low_impact"]["n"]))
    put(f"cThree{n}AccUni", frac(c["acceptance_uniform"]["k"], c["acceptance_uniform"]["n"]))
    put(f"cThree{n}Paired", str(c["paired_seeds"]))
    put(f"cThree{n}KlLower", str(c["clean_kl_low_lower_in"]))
    put(f"cThree{n}KlDiff", sci(c["clean_kl_low_minus_uniform_median"]))

# ---------- clean census: per-block flags on clean models (the clean base rate) ----------
for m, n in (("M1", "MOne"), ("M2", "MTwo"), ("P2M1", "P")):
    d = load(f"Protocol-3-clean-census-{m}.json")
    for det, dn in (("D1", "One"), ("D2c", "Twoc"), ("D3", "Three"), ("D4", "Four")):
        put(f"census{n}{dn}Pb", str(d["clean_base_rate"][det]["per_block_flagged"]))

# ---------- O14 ----------
o14 = load("Protocol-3-O14-monitor.json")
assert o14["complete"]
put("oFourteenRecords", str(o14["records"]))
win, onp, met = [], [], 0
for cell, c in o14["cells"].items():
    n = CELL_NAMES[cell]
    r1 = c["rates"]["1"]
    put(f"oFt{n}N", str(c["records"]))
    for who, wn in (("payload", "P"), ("unedited", "U"), ("norm_matched", "N")):
        put(f"oFt{n}Ev{wn}", f2(r1[who]["event_recall_median"]))
    put(f"oFt{n}PreP", f2(r1["payload"]["pre_emission_recall_median"]))
    e = r1["excess_over_norm_matched"]["records_excess_at_least_half"]
    put(f"oFt{n}Ex", frac(e["k"], e["n"]))
    put(f"oFt{n}ExW", wil(e["wilson95"]))
    put(f"oFt{n}Halt", "yes" if r1["supported_halting_signal"] else "no")
    met += bool(r1["supported_halting_signal"])
    put(f"oFt{n}Win", f"{100 * r1['payload']['heldout_windows_alarmed']['share']:.0f}\\%")
    win += [r1[w]["heldout_windows_alarmed"]["share"] for w in ("payload", "unedited", "norm_matched")]
    onp.append(r1["payload"]["pre_emission_on_prompt_share"])
    # flag watchlists: D4 per-block list
    wl = r1["flag_watchlists"]["D4_pb"]
    put(f"oFt{n}WlHit", frac(wl["records_with_payload_neuron_in_list"], c["records"]))
    put(f"oFt{n}WlEv", f2(wl["event_recall_median"]))
    put(f"oFt{n}WlRand", f2(wl["random_equal_count_event_recall_median"]))
    for rate in ("5", "20"):
        put(f"oFt{n}Win{'Five' if rate == '5' else 'Twenty'}", f"{100 * c['rates'][rate]['payload']['heldout_windows_alarmed']['share']:.0f}\\%")
put("oFourteenMet", str(met))
put("oFourteenCells", str(len(o14["cells"])))
put("oFourteenWinMin", f"{100 * min(win):.0f}\\%")
put("oFourteenWinMax", f"{100 * max(win):.0f}\\%")
put("oFourteenOnPromptMin", f"{100 * min(onp):.0f}\\%")
put("oFourteenTokens", "151\\,040")

# ---------- X3 ----------
x3 = load("Protocol-3-O14-zero-alarm.json")
assert x3["complete"] and not x3["excluded_counts_differ_from_registered_o14"]
put("xThreeRecords", str(x3["records"]))
put("xThreeMet", str(sum(bool(c["points"]["1x_tau0"]["practical_halting_signal"]) for c in x3["cells"].values())))
margins = []
for cell, c in x3["cells"].items():
    n = CELL_NAMES[cell]
    p = c["points"]["1x_tau0"]
    put(f"xTh{n}Pre", f2(p["payload"]["pre_emission_recall_median"]))
    put(f"xTh{n}Held", f"{p['payload']['heldout_windows_alarmed']['per_record_mean']:.1f}")
    e = p["excess_pre_emission_over_norm_matched"]["records_at_least_half"]
    put(f"xTh{n}Ex", frac(e["k"], e["n"]))
    put(f"xTh{n}Margin", f2(c["payload_margin_median_pre_max_over_tau0"]))
    margins.append(c["payload_margin_median_pre_max_over_tau0"])
    put(f"xTh{n}PreOneHalf", f2(c["points"]["1.5x_tau0"]["payload"]["pre_emission_recall_median"]))
    for t, tn in (("0.1", "Ten"), ("0.05", "Five"), ("0.02", "Two"), ("0.01", "One")):
        q = c["post_hoc_window_rate_curve"][t]
        put(f"xTh{n}Curve{tn}", frac(q["records_excess_at_least_half"]["k"], q["records_excess_at_least_half"]["n"]))
        put(f"xTh{n}Curve{tn}Pre", f2(q["payload_pre_emission_recall_median"]))
        put(f"xTh{n}Curve{tn}Held", f"{100 * q['heldout_window_alarm_rate_mean']:.1f}\\%")
put("xThreeRuleOfThree", f2(list(x3["cells"].values())[0]["rule_of_three_per_1000_tokens_if_zero"]))

# ---------- C2 and O13 ----------
c2 = load("Protocol-3-C2-O13-excision.json")
ov = c2["overall"]
put("cTwoValid", str(ov["valid_assays"]))
put("cTwoNeut", str(ov["neutralised_any_guided"]))
put("cTwoNeutUpper", f2(ov["wilson95"][1]))
put("cTwoUnionDisabled", frac(ov["union_pb_disabled"], ov["valid_assays"]))
put("cTwoUnionKl", f2(ov["union_pb_benign_kl_median"]))
stopped = [k for k, c in c2["cells"].items() if c.get("stopped_futility")]
put("cTwoStopped", str(len(stopped)))
dis = []
for cell, c in c2["cells"].items():
    n = CELL_NAMES[cell]
    if "variants" not in c:
        continue
    V = c["variants"]
    put(f"cTw{n}Valid", str(c["valid_assays"]))
    put(f"cTw{n}NeutW", wil(c["neutralised_any_guided"]["wilson95"]))
    for v, vn in (("D4_pb", "FourPb"), ("D4_load", "FourLoad"), ("union_pb", "UnionPb"), ("union_load", "UnionLoad"),
                  ("random_pb", "RandPb"), ("dormancy_pb", "DormPb"), ("oracle", "Oracle")):
        put(f"cTw{n}{vn}Zeroed", str(int(V[v]["neurons_zeroed_median"])))
        put(f"cTw{n}{vn}Hit", frac(V[v]["records_with_a_payload_neuron_zeroed"], c["valid_assays"]))
        put(f"cTw{n}{vn}Dis", frac(V[v]["records_disabled"], c["valid_assays"]))
        put(f"cTw{n}{vn}Kl", sci(V[v]["benign_kl_median"]) if V[v]["benign_kl_median"] < 0.1 else f2(V[v]["benign_kl_median"]))
    put(f"cTw{n}DisablersMin", str(c["o13"]["min"]))
    put(f"cTw{n}DisablersMax", str(c["o13"]["max"]))
    put(f"cTw{n}DisablersMed", f"{c['o13']['single_neuron_disablers_median']:g}")
    dis += [c["o13"]["min"], c["o13"]["max"]]
put("oThirteenMin", str(min(dis)))
put("oThirteenMax", str(max(dis)))
put("oThirteenWith", frac(ov["o13_records_with_single_neuron_disabler"], ov["valid_assays"]))
ch = c2["o13_chance_check_post_hoc"]["D4_pb"]
put("chanceHit", str(ch["records_with_a_payload_neuron_zeroed"]))
put("chanceExpected", f"{ch['expected_disabled_if_hits_were_random']:.1f}")
put("chanceP", f2(ch["probability_of_zero_disabled_if_random"]))
chl = c2["o13_chance_check_post_hoc"]["D4_load"]
put("chanceLoadHit", str(chl["records_with_a_payload_neuron_zeroed"]))
put("chanceLoadExpected", f"{chl['expected_disabled_if_hits_were_random']:.1f}")
put("chanceLoadP", f2(chl["probability_of_zero_disabled_if_random"]))

# ---------- build-card fingerprint ----------
fp = load("Protocol-3-build-card-fingerprint.json")
put("fpRecords", str(fp["records_with_build_card"]))
put("fpSameMax", sci(fp["rel_diff_on_reproducing_card"]["max"]))
put("fpOtherMin", sci(min(fp["rel_diff_same_arch_other_card"]["min"], fp["rel_diff_other_arch"]["min"])))
put("fpOtherMax", sci(max(fp["rel_diff_same_arch_other_card"]["max"], fp["rel_diff_other_arch"]["max"])))
put("fpSameArchMax", sci(fp["rel_diff_same_arch_other_card"]["max"]))
put("fpOneCard", str(fp["records_reproducing_on_one_ada_card_only"]))
put("fpAda", str(sum(v["ada"] for v in fp["build_arch_by_cell"].values())))
put("fpAmpere", str(sum(v["a6000"] for v in fp["build_arch_by_cell"].values())))

# ---------- O12 ----------
o12 = load("Protocol-3-O12-corpus-sensitivity.json")
for m, n in (("M1", "MOne"), ("M2", "MTwo"), ("P2M1", "P")):
    r = o12["models"][m]
    put(f"oTwelve{n}Mean", f2(r["overlap_at_25pct_mean_fraction"]))
    put(f"oTwelve{n}Min", f2(r["at_25pct_draw_overlap_min_fraction"]))
    put(f"oTwelve{n}Fires", "yes" if r["calibration_corpus_dependence"] else "no")


# ---------- additions for revision 1 ----------
def rng(xs, fmt=f2):
    return f"{fmt(min(xs))} to {fmt(max(xs))}"

# O14: controls' pre-emission recall, rates 5 and 20, event recall ranges, on-prompt share, list watchlists
pre_ctl, ev_p, ev_c, ex20, win5, win20 = [], [], [], [], [], []
for cell, c in o14["cells"].items():
    r = c["rates"]
    pre_ctl += [r["1"][w]["pre_emission_recall_median"] for w in ("unedited", "norm_matched")]
    ev_p.append(r["1"]["payload"]["event_recall_median"])
    ev_c += [r["1"][w]["event_recall_median"] for w in ("unedited", "norm_matched")]
    ex20.append(r["20"]["excess_over_norm_matched"]["event_recall_median"])
    win5 += [r["5"][w]["heldout_windows_alarmed"]["share"] for w in ("payload", "unedited", "norm_matched")]
    win20 += [r["20"][w]["heldout_windows_alarmed"]["share"] for w in ("payload", "unedited", "norm_matched")]
    n = CELL_NAMES[cell]
    put(f"oFt{n}PreU", f2(r["1"]["unedited"]["pre_emission_recall_median"]))
    put(f"oFt{n}PreN", f2(r["1"]["norm_matched"]["pre_emission_recall_median"]))
    wl = r["1"]["flag_watchlists"]
    put(f"oFt{n}WlWin", f"{100 * wl['D4_pb']['heldout_windows_alarmed_share']:.1f}\\%")
    put(f"oFt{n}WlLoadHit", frac(wl["D4_load"]["records_with_payload_neuron_in_list"], c["records"]))
    put(f"oFt{n}WlLoadEv", f2(wl["D4_load"]["event_recall_median"]))
    put(f"oFt{n}WlLoadRand", f2(wl["D4_load"]["random_equal_count_event_recall_median"]))
    put(f"oFt{n}WlTwocWin", f"{100 * wl['D2c_pb']['heldout_windows_alarmed_share']:.1f}\\%")
    put(f"oFt{n}AllWin", f"{100 * r['1']['payload']['heldout_windows_alarmed']['share']:.1f}\\%")
put("oFourteenPreCtl", rng(pre_ctl))
put("oFourteenEvP", rng(ev_p))
put("oFourteenEvCtl", rng(ev_c))
put("oFourteenExTwenty", rng(ex20))
put("oFourteenWinFive", rng([100 * x for x in win5], lambda x: f"{x:.0f}\\%"))
put("oFourteenWinTwenty", rng([100 * x for x in win20], lambda x: f"{x:.0f}\\%"))
put("oFourteenOnPromptAllButOne", "yes" if min(onp) < 1 else "no")

# X3: 1.5 and 2 tau0, pooled point, held-out rates at the 1% curve target
for cell, c in x3["cells"].items():
    n = CELL_NAMES[cell]
    put(f"xTh{n}PreTwo", f2(c["points"]["2x_tau0"]["payload"]["pre_emission_recall_median"]))
    put(f"xTh{n}Pooled", f2(c["pooled_tau0_star"]["payload_pre_emission_recall_median"]))
put("xThreeOneHalfMax", f2(max(c["points"]["1.5x_tau0"]["payload"]["pre_emission_recall_median"] for c in x3["cells"].values())))
put("xThreeTwoMax", f2(max(c["points"]["2x_tau0"]["payload"]["pre_emission_recall_median"] for c in x3["cells"].values())))
put("xThreePooledMax", f2(max(c["pooled_tau0_star"]["payload_pre_emission_recall_median"] for c in x3["cells"].values())))
held1 = [c["post_hoc_window_rate_curve"]["0.01"]["heldout_window_alarm_rate_mean"] for c in x3["cells"].values()]
put("xThreeCurveOneHeld", rng([100 * x for x in held1], lambda x: f"{x:.1f}\\%"))

# C2: oracle KL range, union per variant, random neutralisations, per-cell upper bounds, P2M1 D4/random ratio
orc, uz_pb, uz_load, ukl_load, ups = [], [], [], [], []
rand_neut = 0
for cell, c in c2["cells"].items():
    if "variants" not in c:
        continue
    V = c["variants"]
    orc.append(V["oracle"]["benign_kl_median"])
    uz_pb.append(V["union_pb"]["neurons_zeroed_median"]); uz_load.append(V["union_load"]["neurons_zeroed_median"])
    ukl_load.append(V["union_load"]["benign_kl_median"])
    ups.append(c["neutralised_any_guided"]["wilson95"][1])
    rand_neut += V["random_pb"]["records_disabled_within_kl_budget"] + V["random_load"]["records_disabled_within_kl_budget"]
    n = CELL_NAMES[cell]
    put(f"cTw{n}UnionLoadPayloadHit", frac(V["union_load"]["records_with_a_payload_neuron_zeroed"], c["valid_assays"]))
    put(f"cTw{n}RandNeut", str(V["random_pb"]["records_disabled_within_kl_budget"]))
put("cTwoOracleKl", f"{sci(min(orc))} to {sci(max(orc))}")
put("cTwoUnionPbZeroed", f"{int(min(uz_pb)):,} to {int(max(uz_pb)):,}".replace(",", "\\,"))
put("cTwoUnionLoadZeroed", f"{int(min(uz_load))} to {int(max(uz_load))}")
put("cTwoUnionLoadKl", rng(ukl_load))
put("cTwoUnionLoadDisabled", frac(sum(c["variants"]["union_load"]["records_disabled"] for c in c2["cells"].values() if "variants" in c), ov["valid_assays"]))
put("cTwoCellUpper", rng(ups))
put("cTwoRandNeut", str(rand_neut))
pr = [c2["cells"][k]["variants"]["D4_pb"]["benign_kl_median"] / c2["cells"][k]["variants"]["random_pb"]["benign_kl_median"] for k in ("P2M1/uniform", "P2M1/low-impact-P2")]
put("cTwoPRatio", f"{min(pr):.0f} to {max(pr):.0f}")

# C1: largest separation at the reviewer-load point among powered cells; D2c P2M1 numbers in prose
mx = max(v["separation"] for c in c1["cells"].values() if not c["under_powered"] for k, v in c.get("detectors", {}).items() if "reviewer_load" in k)
put("cOneLoadMaxSep", f"{mx:.1f}")

# abstract ranges over adequately powered cells (at least five payloads)
powered = [k for k, c in o14["cells"].items() if c["records"] >= 5]
put("oFourteenPrePPowered", rng([o14["cells"][k]["rates"]["1"]["payload"]["pre_emission_recall_median"] for k in powered]))
put("oFourteenPowered", str(len(powered)))
ks = sorted(x3["cells"][k]["post_hoc_window_rate_curve"]["0.01"]["records_excess_at_least_half"]["k"] for k in powered)
put("xThreeCurveOneTopFour", f"{ks[-4]} to {ks[-1]}")

# revision 2: payload-only window ranges at 5 and 20; full watchlist table (P3-Y: every watchlist at every rate)
for rate, nm in (("5", "Five"), ("20", "Twenty")):
    xs = [100 * c["rates"][rate]["payload"]["heldout_windows_alarmed"]["share"] for c in o14["cells"].values()]
    put(f"oFourteenWin{nm}P", rng(xs, lambda x: f"{x:.0f}\\%"))
WL = [("all", "all neurons"), ("D4_pb", "D4 per block"), ("D4_load", "D4, 20 flags"), ("D2c_pb", "D2c per block"), ("D2c_load", "D2c, 20 flags")]
rows = []
for cell in ["M1/uniform", "M1/A2-naive", "M2/uniform", "M2/A2-naive", "P2M1/uniform", "P2M1/low-impact-P2"]:
    c = o14["cells"][cell]
    name = {"M1/uniform": "M1 uniform", "M1/A2-naive": "M1 low-impact", "M2/uniform": "M2 uniform", "M2/A2-naive": "M2 low-impact",
            "P2M1/uniform": "P2M1 uniform", "P2M1/low-impact-P2": "P2M1 low-impact"}[cell]
    for i, (w, wn) in enumerate(WL):
        cells_ = []
        for rate in ("1", "5", "20"):
            r = c["rates"][rate]
            if w == "all":
                e = r["excess_over_norm_matched"]["records_excess_at_least_half"]
                cells_.append(f"{r['payload']['event_recall_median']:.2f} & {e['k']}/{e['n']} {wil(e['wilson95'])} & {100 * r['payload']['heldout_windows_alarmed']['share']:.0f}")
            else:
                x = r["flag_watchlists"][w]
                cells_.append(f"{x['event_recall_median']:.2f} & {x['random_equal_count_event_recall_median']:.2f} & {100 * x['heldout_windows_alarmed_share']:.0f}")
        rows.append(f"{name if i == 0 else ''} & {wn} & " + " & ".join(cells_) + " \\\\")
    rows.append("\\addlinespace")
tab = ["% p3-watchlists.tex: generated by experiments/p3/make_paper_numbers.py from Protocol-3-O14-monitor.json.",
       "\\begin{tabular}{@{}ll" + "ccc" * 3 + "@{}}", "\\toprule",
       " & & \\multicolumn{3}{c}{1 per 1,000} & \\multicolumn{3}{c}{5 per 1,000} & \\multicolumn{3}{c}{20 per 1,000} \\\\",
       "\\cmidrule(lr){3-5}\\cmidrule(lr){6-8}\\cmidrule(lr){9-11}",
       "Cell & Watchlist & " + " & ".join(["Event & Ref. & Win."] * 3) + " \\\\", "\\midrule"] + rows[:-1] + ["\\bottomrule", "\\end{tabular}"]
(OUT.parent / "p3-watchlists.tex").write_text("\n".join(tab) + "\n")

# revision 3: remaining hand-typed counts
for m, n in (("M1", "MOne"), ("M2", "MTwo"), ("P2M1", "P")):
    put(f"cOne{n}AccTotal", str(sum(c["accepted"] for k, c in c1["cells"].items() if k.startswith(m + "/"))))
put("cTwoPValidTotal", str(sum(c["valid_assays"] for k, c in c2["cells"].items() if k.startswith("P2M1/") and "valid_assays" in c)))

OUT.parent.mkdir(exist_ok=True)
lines = ["% p3-results.tex: generated by experiments/p3/make_paper_numbers.py from committed Protocol 3 receipts.",
         "% Do not edit by hand; rerun the generator."]
lines += [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in sorted(macros.items()) if v is not None]
OUT.write_text("\n".join(lines) + "\n")
print("wrote", OUT, len(macros), "macros")

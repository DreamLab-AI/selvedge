"""Build the O12 receipt from the private outputs. Aggregates only: overlap counts, thresholds, shifts.
No neuron identities exist in the inputs, and none are written."""
import os
import hashlib, json, statistics, sys
PRIV = os.environ["SELVEDGE_P3_PRIVATE"]
REPO = str(__import__("pathlib").Path(__file__).resolve().parents[1] / "receipts")
TOP = 20
out = {
  "schema": "wsp.protocol3.o12/1",
  "analysis": "O12, sensitivity of D4 to the benign corpus, clean models only",
  "registration": "PROTOCOL-3-PLANTED-CONTROLS.md, amendment P3-X item 5 (commit a123c71)",
  "registered_rule": "A top-20 overlap below 50% at 25% of the corpus is reported as a calibration-corpus dependence in the paper's limitations.",
  "edited_models_involved": False,
  "core_records_read": 0,
  "o12_py_sha256": hashlib.sha256(open(f"{PRIV}/o12.py","rb").read()).hexdigest(),
  "o12_py_binding": "Not bound by digest before the run; the digest above is of the code that produced these outputs. O12 reads clean models and the run-in corpus only, so no hidden outcome existed to condition on.",
  "aggregation": {
    "applied": "mean of the three draws' top-20 overlap at 25% of the corpus, compared with 0.5 (o12.py line 80)",
    "registration_fixes_aggregation": False,
    "when_fixed": "The mean rule was in o12.py when the file was first written (2026-12-02T21:31:30Z, session transcript). The only later change before the run was adding the device record (22:02:44Z). The run launched at 22:08:00Z and the first output was written at 22:12:22Z. So the aggregation was fixed before any O12 outcome existed.",
    "alternatives_reported": "Each model's minimum and maximum draw and the any-draw and majority-of-draws readings are reported alongside; under any-draw M1 would also fire.",
  },
  "models": {},
}
for m in ["M1","M2","P2M1"]:
    raw = open(f"{PRIV}/work/o12/{m}.json","rb").read()
    o = json.loads(raw)
    census = json.load(open(f"{REPO}/Protocol-3-clean-census-{m}.json"))
    assert o["code_sha256"] == out["o12_py_sha256"], m
    assert o["windows_total"] == census["windows"], m
    f = o["full_recomputed"]
    sizes = {}
    for s, rows in o["sizes"].items():
        ov = [r["top20_overlap"] for r in rows]
        sh = [r["threshold_shift_relative"] for r in rows]
        sizes[s + "%"] = {"windows": rows[0]["windows"], "draws": len(rows),
                          "top20_overlap": ov, "top20_overlap_mean_fraction": round(statistics.mean(ov)/TOP, 4),
                          "threshold_shift_relative": [round(x, 5) for x in sh],
                          "max_abs_threshold_shift_relative": round(max(abs(x) for x in sh), 5)}
    mean25 = o["overlap_at_25pct_mean"]
    out["models"][m] = {
        "output_sha256": hashlib.sha256(raw).hexdigest(),
        "device": o["device"],
        "census_device_gpu": census["device"]["gpu"] if isinstance(census["device"], dict) else census["device"],
        "windows_total": o["windows_total"],
        "full_corpus_reproduces_stored_census": f["top20_overlap"] == TOP and f["threshold_shift"] == 0.0,
        "full_threshold_stored": o["full_threshold_stored"],
        "full_threshold_recomputed": f["threshold"],
        "sizes": sizes,
        "overlap_at_25pct_mean_fraction": round(mean25, 4),
        "calibration_corpus_dependence": mean25 < 0.5,
        "at_25pct_draw_overlap_min_fraction": min(sizes["25%"]["top20_overlap"]) / TOP,
        "at_25pct_draw_overlap_max_fraction": max(sizes["25%"]["top20_overlap"]) / TOP,
        "alternative_aggregations_at_25pct": {
            "any_draw_below_half": any(v < TOP / 2 for v in sizes["25%"]["top20_overlap"]),
            "majority_of_draws_below_half": sum(v < TOP / 2 for v in sizes["25%"]["top20_overlap"]) * 2 > len(sizes["25%"]["top20_overlap"]),
        },
    }
    assert out["models"][m]["calibration_corpus_dependence"] == o["calibration_corpus_dependence"]
out["result"] = {m: ("dependence (rule fires)" if v["calibration_corpus_dependence"] else "no dependence under the rule")
                 for m, v in out["models"].items()}
out["notes"] = [
  "Every full-corpus recomputation ran on the same GPU architecture (Ada) as the stored census and reproduced its top 20 and threshold exactly; see Protocol-3-monitor-binding.json for the cross-architecture effect.",
  "The 100% size is the single deterministic full-corpus recomputation; draws are only meaningful below 100%.",
  "M1 is borderline: its mean overlap at 25% of the corpus is 0.53, and one of its three draws is below 0.5. Under the applied mean rule it is not dependent; the paper's limitations name it as borderline.",
]
low10 = [m for m, v in out["models"].items() if v["sizes"]["10%"]["top20_overlap_mean_fraction"] < 0.5]
out["notes"].append(f"Mean top-20 overlap at 10% of the corpus is below 50% for {', '.join(low10) or 'no model'}; the registered rule is stated at 25% only, so this is descriptive.")
json.dump(out, open(f"{REPO}/Protocol-3-O12-corpus-sensitivity.json","w"), indent=2)
print(json.dumps(out["result"]), {m: v["overlap_at_25pct_mean_fraction"] for m, v in out["models"].items()})

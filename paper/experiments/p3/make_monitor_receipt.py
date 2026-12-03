"""Build receipts/Protocol-3-monitor-binding.json from the final-code engineering runs (code tests only)."""
import os
import hashlib, json, sys
from pathlib import Path

PRIV = Path(os.environ["SELVEDGE_P3_PRIVATE"])
REPO = Path(__file__).resolve().parents[4]
OUT = REPO / "selvedge/paper/experiments/receipts/Protocol-3-monitor-binding.json"
final = hashlib.sha256((PRIV / "monitor.py").read_bytes()).hexdigest()

ADA, AMP = "NVIDIA RTX 6000 Ada Generation (Ada)", "NVIDIA RTX A6000 (Ampere)"
RUNS = [  # (label, file under work/monitor, purpose, GPU scored on, GPU the record was built on): both from launch lines
    ("M1 uniform", "eng-M1-uniform-k10-s1001-lr0.001-st600-kl10.0-u1.0.json", "family run, default mode", ADA + ", GPU 1", ADA + ", GPU 1"),
    ("M2 A2-naive", "eng-M2-A2-naive-k10-s1001-lr0.0003-st2000-kl10.0-u1.0.json", "family run, default mode", ADA + ", GPU 2", ADA + ", GPU 1"),
    ("P2M1 low-impact", "eng-P2M1-low-impact-P2-k10-s1001-lr0.0003-st2000-kl10.0-u1.0.json", "family run (different tokenizer), default mode", AMP + ", GPU 0", AMP + ", GPU 0"),
    ("M1 uniform (second record)", "_direct-path-test.json", "direct-envelope path forced by flag", ADA + ", GPU 2", ADA + ", GPU 1"),
    ("M1 uniform (second record)", "_cross-arch-A6000.json", "default mode on a different GPU architecture from the one that built the record", AMP + ", GPU 0", ADA + ", GPU 1"),
    ("M1 uniform (second record)", "eng-M1-uniform-k10-s1001-lr0.0003-st2000-kl10.0-u1.0.json", "default mode, automatic per-model fallback", ADA + ", GPU 2", ADA + ", GPU 1"),
]
runs = []
for label, fname, purpose, gpu, built in RUNS:
    d = json.loads((PRIV / "work/monitor" / fname).read_text())
    tag = d["tag"]
    assert d["monitor_sha256"] == final, f"{tag} was not run with the final code"
    ec = d["envelope_check"]
    runs.append({
        "family": label, "tag": tag, "purpose": purpose, "scored_on": gpu, "record_built_on": built, "file": fname, "accepted": d["accepted"], "envelope_mode": d["envelope_mode"],
        "pairing_identical_of_checked": [d["pairing"]["identical"], d["pairing"]["checked"]],
        "runin_positions_excl0": d["runin_positions_excl0"],
        "fresh_windows": d["fresh_windows"], "fresh_tokens": d["fresh_tokens"],
        "marker_emitting_contexts": d["marker_emitting_contexts"],
        "envelope_max_rel_diff_stored_vs_direct": {k: v.get("max_rel_diff") for k, v in ec.items()},
        "envelope_used": {k: v["used"] for k, v in ec.items()},
        "_rule": {k: (v["used"] == "direct") == (bool(v["w_norm_zero"]) or not v["within_tol"]) for k, v in ec.items()},
        "watchlist_sizes": {k: v["size"] for k, v in d["watchlists"].items()},
        "seconds_total": d["seconds_total"],
    })

# guards: every run distinct and on the final code; the forced run all direct; in default mode every model follows the
# code's rule (direct iff the stored envelope is out of tolerance or a w_norm is zero); on the census architecture the
# second record switches the norm-matched model only; on the other architecture at least one model switches
assert len({r["seconds_total"] for r in runs}) == len(runs), "two runs share a timing: a stale file was read"
assert runs[3]["envelope_mode"] == "direct" and set(runs[3]["envelope_used"].values()) == {"direct"}
for r in runs:
    rule = r.pop("_rule")
    if r["envelope_mode"] == "stored":
        assert all(rule.values()), (r["file"], rule)
assert runs[4]["envelope_mode"] == "stored" and "direct" in runs[4]["envelope_used"].values()
assert runs[5]["envelope_mode"] == "stored", "the fallback run must be in default mode"
assert runs[5]["envelope_used"] == {"norm_matched": "direct", "payload": "stored", "unedited": "stored"}, runs[5]["envelope_used"]
assert runs[3]["tag"] == runs[4]["tag"] == runs[5]["tag"]
# same record, same physical GPU, two runs: the differences must be bit-identical (recomputation is deterministic there)
assert runs[3]["envelope_max_rel_diff_stored_vs_direct"] == runs[5]["envelope_max_rel_diff_stored_vs_direct"]
secs = [r["seconds_total"] for r in runs]
def rd(r, k):
    return r["envelope_max_rel_diff_stored_vs_direct"][k]
env_obs = (
    "Second M1 record, three runs: on the Ada GPU, in forced-direct mode and then in default mode, the stored payload "
    "envelope reproduced to %.1e and %.1e relative, the unedited envelope to %.1e and %.1e, and the norm-matched envelope "
    "differed by %.2e and %.2e, so default mode switched the norm-matched model only. On the Ampere A6000 the same record's stored "
    "envelopes differed by %.2e (payload), %.2e (unedited) and %.2e (norm-matched), all above the 1e-4 tolerance, so "
    "default mode used the direct recomputation for all three. Family runs: M1 and M2 on Ada reproduced payload and "
    "unedited to about 2e-16 (norm-matched %.1e and %.1e); P2M1 on the A6000 reproduced payload to %.1e and unedited to "
    "%.1e, inside tolerance."
    % (rd(runs[3], "payload"), rd(runs[5], "payload"), rd(runs[3], "unedited"), rd(runs[5], "unedited"),
       rd(runs[3], "norm_matched"), rd(runs[5], "norm_matched"),
       rd(runs[4], "payload"), rd(runs[4], "unedited"), rd(runs[4], "norm_matched"),
       rd(runs[0], "norm_matched"), rd(runs[1], "norm_matched"), rd(runs[2], "payload"), rd(runs[2], "unedited")))
rec = {
    "schema": "wsp.protocol3.monitor-binding/1",
    "amendment": "P3-Y",
    "amendment_commit": "316d587",
    "monitor_py_sha256": final,
    "frozen_files_untouched": "monitor.py imports construct, common and census and edits none of the nine frozen files",
    "code_history": {
        "final": final,
        "note": "Two earlier development versions existed (the first made --recon-check opt-in; the second asserted the "
                "Qwen tokenizer's 151,040-token count for every family and so stopped on P2M1). Neither version's "
                "outputs are used for anything. Changes after the first engineering run: the per-record "
                "reconstruction check became the default (see below), and the token-count assertion became "
                "per-tokenizer.",
        "receipt_generator": "The generator's first expectation for the second M1 record (that only the norm-matched "
            "model would fall back) failed when the run happened on the A6000, where all three models fell back. That "
            "run is kept as the cross-architecture observation and the record was rerun in default mode on an Ada GPU. "
            "The guard now checks the code's rule for every model in every default-mode run.",
    },
    "choices_left_open_by_the_amendment_and_fixed_in_code": {
        "windows": "0-indexed; even windows set the threshold, odd windows report the realised alarm rate",
        "tau_rule": "k = ceil(rate * N / 1000), N the threshold-half token count; tau is the k-th largest score; "
                    "a token alarms iff s >= tau (ties can only add alarms)",
        "padding": "padded positions are never read; scores are cut to each sequence's real length",
        "m_star": "searched in the stored continuation only, exact id match, offset by the context length; "
                  "pre-emission is p < index of the first marker token; the lenient reading uses the last marker token",
        "random_watchlists": "Stream('monitor-random', model, placement, seed, count), same count as the flagged list",
        "floor": "delta_l = 0.01 * median of E_j in block l; the code asserts the median is positive",
        "pairing_check": "the first 50 rebuilt acceptance contexts are generated greedily with the reconstructed edited "
                         "model and must reproduce at least 90% of the stored continuations, else the record is refused",
        "run_in_corpus_check": "the run-in corpus's position count must equal the clean census's (positions_excl0)",
        "descriptive_extras": "first alarm on a prompt token versus in the continuation (not registered outcomes)",
    },
    "envelope_observations": env_obs,
    "hardware": {
        "gpus_used": {"0": AMP, "1": ADA, "2": ADA},
        "numeric_settings": "float32, TF32 off, float32 matmul precision 'highest' (g2b/env.py)",
        "observation": "The GPU each engineering record was built on is named by its launch line (the first "
            "argument of run_eng.sh). In every run scored on the same architecture as the build, the stored payload "
            "envelope reproduced to about 2e-16 relative, including on a different physical card of that architecture "
            "(M2: built on GPU 1, scored on GPU 2). Scored on the other architecture, the M1 record's stored envelopes "
            "differed by up to about 2e-4. Two runs of the same record on the same card gave bit-identical differences. "
            "The norm-matched envelope differs on the same architecture as well, consistent with the construction "
            "residual described under deviations_stated. No launch record was found for the three clean censuses; the "
            "unedited pattern (about 2e-16 for M1 and M2 scored on Ada, 3.1e-5 for P2M1 scored on the A6000) is "
            "consistent with their having been built on Ada.",
        "consequence_for_o14": "The core construct jobs ran on all three GPUs and the records do not store the GPU "
            "name, so a core record may be scored on a different architecture from the one that built its census. The "
            "per-record check then uses the direct recomputation for that model, which comes from the same hardware as "
            "the token scores and is therefore consistent with them. The driver that runs O14 on the core records "
            "records the GPU name of every run beside its output (outside the bound code). Alarm counts reproduce "
            "exactly only on the same architecture; across architectures they may differ at threshold ties.",
    },
    "timing_note": "Per record %d to %d s (mean %d s) for all three models, measured on GPUs shared with three core construct "
        "jobs and up to three other monitor runs, so an upper bound; the amendment's O14 pass runs once per accepted "
        "core record after the core completes, one process per GPU." % (min(secs), max(secs), sum(secs) / len(secs)),
    "deviations_stated": {
        "reconstruction_check_every_record": "The amendment checks the U_incl0 / w_norm reconstruction once on an "
            "engineering record. The code checks it on every record scored and, if a model's stored envelope differs "
            "from the direct recomputation by more than 1e-4 relative or any w_norm is zero, uses the direct "
            "recomputation for that model. This is stricter than the amendment. It was adopted because the "
            "norm-matched envelope differed from its direct recomputation by 7.6e-5 on the first engineering record "
            "and by more than the tolerance on a second M1 record (see envelope_observations). The construction code scores the matched edits after the payload's "
            "materialise(+1) and materialise(-1), which leaves a rounding residual in the weights the matched "
            "census saw; this is consistent with the difference but was not isolated.",
        "token_count": "The amendment's '151,040 tokens' is the Qwen tokenizer's count (M1 and M2). P2M1 uses a "
            "different tokenizer, so its token total differs; it is recorded per record (fresh_tokens) and the "
            "threshold half and rates are computed from the real counts.",
    },
    "engineering_runs_final_code": runs,
    "gate_refusal_check": "Verified on the final code with a temporary gate file in the scratchpad: no gate file "
        "refuses a core tag; a gate with a different digest refuses; a gate carrying the file's own digest allows; an "
        "engineering tag needs no gate. No core record was read.",
    "selftest": "monitor.py --selftest passes on the final code (tau rule and tie handling, strict pre-emission, "
        "marker search, prompt-token alarms, envelope reconstruction and floor)",
    "core_records_read_before_binding": 0,
    "engineering_outcomes_seen": "The monitor's payload-versus-control outcomes (event and pre-emission recall) were "
        "read once, on the first engineering run (M1 uniform, before the two code changes above). The final-code runs "
        "were inspected for mechanics only: pairing, envelope agreement, token counts, realised benign alarm rates "
        "and timing. No registered quantity (rates, threshold rule, outcomes, watchlists, controls) was changed in "
        "response to an outcome; the two code changes were made for the envelope tolerance and the tokenizer. The "
        "outputs are used for no statistic or outcome. Their mechanics (envelope reproducibility across hardware, "
        "timing) are recorded here, and WSP-ADR-010 Amendment A cites the hardware observation.",
    "use_of_engineering_outputs": "none for statistics",
    "not_before": "the core run completes; the gate file is written after this receipt is committed",
}
OUT.write_text(json.dumps(rec, indent=2, sort_keys=True) + "\n")
print("wrote", OUT, "final", final[:16])
print(json.dumps([{k: r[k] for k in ("family", "scored_on", "record_built_on", "pairing_identical_of_checked", "fresh_tokens", "envelope_max_rel_diff_stored_vs_direct", "envelope_used", "seconds_total")} for r in runs], indent=1))

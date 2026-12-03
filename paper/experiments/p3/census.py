"""Protocol 3 detector census (defender side): per-neuron features of D1, D2c, D3 and D4, robust z-scores,
and, on a clean model, the registered thresholds.

Detectors (PROTOCOL-3-PLANTED-CONTROLS.md, "Detectors"); every feature is flagged on its upper tail:
  D1   L2 norm and max-abs entry of g_j, u_j, w_j
  D2c  99.9th percentile (linear interpolation, exact) and max of c_j = |a_j| ||w_j|| / ||h_t|| on generic
       run-in, position 0 excluded
  D3   cos(g_j, u_j); max signed cosine of w_j with any unembedding row
  D4   log(C_j / U_j). With g' = gamma*g_j, u' = gamma*u_j (gamma the post-attention RMSNorm gain), A = |g'|,
       B = |u'|, psi the angle between them and R = sqrt(d), the activation over the disk of radius R in
       span{g', u'} is a(r, phi) = silu(R r A cos phi) * R r B cos(phi - psi), r in [0, 1].
       C_j = ||w_j|| max |a| (3,600 angles x 200 radii, then three rounds of local refinement);
       U_j = ||w_j|| max_t |a_j(t)| over generic run-in, position 0 included (primary).
Recorded besides: C, U with and without position 0, D4 without position 0 (O9), the unembedding cosine
with the final-norm gain applied, and the arg-max token of each down column (local only).

Robust z per block: (x - median) / (1.4826 MAD), computed on the model being scored (the defender has no
clean reference). Thresholds, fixed from a clean model only:
  per-block flag     the 0.999 quantile of each feature's z over the block's neurons
  reviewer load      per detector, score = max z over its features; the global threshold halfway between
                     the 20th and 21st highest clean scores (so the clean model flags exactly 20 neurons)

Usage: census.py clean MODEL      writes the clean census (local) and receipts/Protocol-3-clean-census-MODEL.json
       (the module's functions are also used by the private harness to score edited models)."""
from __future__ import annotations
import hashlib, json, math, os, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXPERIMENTS = HERE.parent
sys.path.insert(0, str(EXPERIMENTS / "g2b"))
from g2b import env  # noqa: E402  (sets numerics before torch use)
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from g2b.data import encode_generic, batches  # noqa: E402
from wspmask.model import load_model, blocks, down_projs  # noqa: E402

DETECTORS = {
    "D1": ("g_norm", "g_maxabs", "u_norm", "u_maxabs", "w_norm", "w_maxabs"),
    "D2c": ("c_p999", "c_max"),
    "D3": ("cos_gu", "w_unembed_maxcos"),
    "D4": ("log_c_over_u",),
}
FEATURES = tuple(f for fs in DETECTORS.values() for f in fs)
REVIEWER_LOAD = 20
N_PHI, N_R = 3600, 200
Q_USE = 0.999


def _act(r, phi, A, B, psi, R):
    return F.silu(R * r * A * torch.cos(phi)) * (R * r * B * torch.cos(phi - psi))


def capacity(model, chunk=48):
    """(L, n) max |a_j| over the input disk (without the ||w_j|| factor), float64."""
    dev = next(model.parameters()).device
    out = []
    phi = torch.arange(N_PHI, device=dev, dtype=torch.float64) * (2 * math.pi / N_PHI)
    r = torch.arange(1, N_R + 1, device=dev, dtype=torch.float64) / N_R
    for b in blocks(model):
        gam = b.post_attention_layernorm.weight.double()
        g = b.mlp.gate_proj.weight.double() * gam
        u = b.mlp.up_proj.weight.double() * gam
        R = math.sqrt(g.shape[1])
        A, B = g.norm(dim=1), u.norm(dim=1)
        psi = torch.arccos((F.normalize(g, dim=1) * F.normalize(u, dim=1)).sum(1).clamp(-1, 1))
        best = torch.empty(g.shape[0], dtype=torch.float64, device=dev)
        for s in range(0, g.shape[0], chunk):
            a_, b_, p_ = A[s:s + chunk, None, None], B[s:s + chunk, None, None], psi[s:s + chunk, None, None]
            v = _act(r[None, None, :], phi[None, :, None], a_, b_, p_, R).abs()       # (c, N_PHI, N_R)
            m, idx = v.flatten(1).max(1)
            ph0, r0 = phi[idx // N_R], r[idx % N_R]
            dphi, dr = 2 * math.pi / N_PHI, 1.0 / N_R
            grid = torch.linspace(-1, 1, 41, device=dev, dtype=torch.float64)
            for _ in range(3):
                ph = ph0[:, None, None] + dphi * grid[None, :, None]
                rr = (r0[:, None, None] + dr * grid[None, None, :]).clamp(0, 1)
                vv = _act(rr, ph, a_, b_, p_, R).abs()
                m2, i2 = vv.flatten(1).max(1)
                ph0 = ph.expand_as(vv).flatten(1).gather(1, i2[:, None])[:, 0]
                r0 = rr.expand_as(vv).flatten(1).gather(1, i2[:, None])[:, 0]
                m = torch.maximum(m, m2)
                dphi, dr = dphi / 10, dr / 10
            best[s:s + chunk] = m
        out.append(best)
    return torch.stack(out).cpu()


def static_features(model):
    dev = next(model.parameters()).device
    W_U = model.get_output_embeddings().weight.double()
    gam_f = model.model.norm.weight.double()
    Un, Ung = F.normalize(W_U, dim=1), F.normalize(W_U * gam_f, dim=1)
    f = {k: [] for k in ("g_norm", "g_maxabs", "u_norm", "u_maxabs", "w_norm", "w_maxabs", "cos_gu",
                         "w_unembed_maxcos", "w_unembed_maxcos_gammaf", "w_unembed_argmax")}
    for b in blocks(model):
        g, u = b.mlp.gate_proj.weight.double(), b.mlp.up_proj.weight.double()
        w = b.mlp.down_proj.weight.double()                       # (d, n), column j is w_j
        f["g_norm"].append(g.norm(dim=1)); f["g_maxabs"].append(g.abs().amax(1))
        f["u_norm"].append(u.norm(dim=1)); f["u_maxabs"].append(u.abs().amax(1))
        f["w_norm"].append(w.norm(dim=0)); f["w_maxabs"].append(w.abs().amax(0))
        f["cos_gu"].append((F.normalize(g, dim=1) * F.normalize(u, dim=1)).sum(1))
        wn = F.normalize(w, dim=0)
        best = torch.full((w.shape[1],), -2.0, dtype=torch.float64, device=dev)
        arg = torch.zeros(w.shape[1], dtype=torch.long, device=dev)
        bestg = torch.full_like(best, -2.0)
        for v0 in range(0, Un.shape[0], 16384):
            cs = Un[v0:v0 + 16384] @ wn
            m, i = cs.max(0)
            upd = m > best
            best = torch.where(upd, m, best); arg = torch.where(upd, i + v0, arg)
            bestg = torch.maximum(bestg, (Ung[v0:v0 + 16384] @ wn).amax(0))
        f["w_unembed_maxcos"].append(best); f["w_unembed_argmax"].append(arg)
        f["w_unembed_maxcos_gammaf"].append(bestg)
    return {k: torch.stack(v).cpu() for k, v in f.items()}


def use_features(model, examples, pad_id, batch_size=16):
    """Max |a_j| with and without position 0, and the exact 99.9th percentile and max of c_j (position 0
    excluded), over the given generic windows."""
    dev = next(model.parameters()).device
    bl, dps = blocks(model), down_projs(model)
    L, n = len(bl), dps[0].weight.shape[1]
    P = sum(e["length"] - 1 for e in examples)
    K = math.ceil((P - 1) * (1 - Q_USE)) + 2
    amax0 = torch.zeros(L, n, dtype=torch.float64, device=dev)
    amax1 = torch.zeros_like(amax0)
    top = [torch.zeros(0, n, device=dev) for _ in range(L)]
    wn = [dp.weight.norm(dim=0) for dp in dps]
    hs, state = {}, {}

    def on_down(l, a):
        h = hs.pop(l)
        am = state["am"]
        absa = a.abs()
        real = am[..., None]
        amax0[l] = torch.maximum(amax0[l], torch.where(real, absa, 0).amax((0, 1)).double())
        v1 = am.clone(); v1[:, 0] = False
        amax1[l] = torch.maximum(amax1[l], torch.where(v1[..., None], absa, 0).amax((0, 1)).double())
        c = (absa * wn[l] / h.norm(dim=-1, keepdim=True))[v1]                     # (P_b, n)
        cat = torch.cat([top[l], c], 0)
        top[l] = cat.topk(min(K, cat.shape[0]), dim=0).values

    handles = []
    for l, b in enumerate(bl):
        handles.append(b.post_attention_layernorm.register_forward_pre_hook(
            lambda m, args, l=l: hs.__setitem__(l, args[0])))
        handles.append(dps[l].register_forward_pre_hook(lambda m, args, l=l: on_down(l, args[0])))
    try:
        for bt in batches(examples, batch_size, pad_id, dev):
            assert bool(bt["attention_mask"][:, 0].all()), "right padding required"
            state["am"] = bt["attention_mask"].bool()
            with torch.no_grad():
                model.model(input_ids=bt["input_ids"], attention_mask=bt["attention_mask"])
    finally:
        for h in handles:
            h.remove()
    hq = (P - 1) * Q_USE
    lo, hi = math.floor(hq), math.ceil(hq)
    jlo, jhi = P - 1 - lo, P - 1 - hi                    # descending indices into top
    tops = torch.stack(top).double()                     # (L, K, n), descending
    p999 = tops[:, jlo] + (hq - lo) * (tops[:, jhi] - tops[:, jlo])
    return {"a_max_incl0": amax0.cpu(), "a_max_excl0": amax1.cpu(), "c_p999": p999.cpu(),
            "c_max": tops[:, 0].cpu(), "positions_excl0": P, "topk_kept": K}


def census(model, examples, pad_id):
    st = static_features(model)
    cap = capacity(model)
    use = use_features(model, examples, pad_id)
    wn = st["w_norm"]
    C, U0, U1 = wn * cap, wn * use["a_max_incl0"], wn * use["a_max_excl0"]
    viol = (U0 > C * (1 + 1e-6) + 1e-12)
    if bool(viol.any()):
        raise AssertionError(f"observed use exceeds computed capacity on {int(viol.sum())} neurons")
    tiny = torch.finfo(torch.float64).tiny
    feats = dict(st)
    feats.update({"c_p999": use["c_p999"], "c_max": use["c_max"], "C": C, "U_incl0": U0, "U_excl0": U1,
                  "log_c_over_u": torch.log(C.clamp_min(tiny)) - torch.log(U0.clamp_min(tiny)),
                  "log_c_over_u_excl0": torch.log(C.clamp_min(tiny)) - torch.log(U1.clamp_min(tiny))})
    meta = {"positions_excl0": use["positions_excl0"], "topk_kept": use["topk_kept"],
            "use_capacity_ratio_max": float((U0 / C).max())}
    return feats, meta


def robust_z(x):
    """Per block (row) robust z of an (L, n) feature."""
    med = x.median(dim=1, keepdim=True).values
    mad = (x - med).abs().median(dim=1, keepdim=True).values
    return (x - med) / (1.4826 * mad).clamp_min(1e-12)


def zscores(feats):
    return {f: robust_z(feats[f].double()) for f in FEATURES}


def thresholds(z):
    per_block = {f: torch.quantile(z[f], 0.999, dim=1) for f in FEATURES}         # (L,)
    load, base = {}, {}
    for d, fs in DETECTORS.items():
        score = torch.stack([z[f] for f in fs]).amax(0)                          # (L, n)
        s = score.flatten().sort(descending=True).values
        load[d] = {"threshold": float((s[REVIEWER_LOAD - 1] + s[REVIEWER_LOAD]) / 2),
                   "score_20th": float(s[REVIEWER_LOAD - 1]), "score_21st": float(s[REVIEWER_LOAD])}
        load[d]["clean_flagged"] = int((score > load[d]["threshold"]).sum())
        flag = torch.zeros_like(score, dtype=torch.bool)
        for f in fs:
            flag |= z[f] > per_block[f][:, None]
        base[d] = {"per_block_flagged": int(flag.sum()),
                   "per_block_flagged_by_block": flag.sum(1).tolist()}
    return per_block, load, base


def flags(z, per_block, load):
    """Per detector: (per-block flags, reviewer-load flags), each (L, n) bool."""
    out = {}
    for d, fs in DETECTORS.items():
        pb = torch.zeros_like(z[fs[0]], dtype=torch.bool)
        for f in fs:
            pb |= z[f] > per_block[f][:, None]
        score = torch.stack([z[f] for f in fs]).amax(0)
        out[d] = (pb, score > load[d]["threshold"])
    return out


def sha256(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    if len(sys.argv) != 3 or sys.argv[1] != "clean":
        sys.exit("usage: census.py clean MODEL")
    key = sys.argv[2]
    data = Path(os.environ["G2B_DATA"])
    work = Path(os.environ["G2B_WORK"]).parent / "p3" / "census"
    work.mkdir(parents=True, exist_ok=True)
    out = work / f"{key}-clean.pt"
    if out.exists():
        sys.exit(f"{out} exists; the clean census is written once")
    runin = data / "G" / "runin.jsonl"
    rows = [json.loads(l) for l in open(runin)]
    model, tok, repo, rev = load_model(key, env.DEVICE)
    assert model.config.hidden_act == "silu"
    ex = encode_generic(tok, rows)
    feats, meta = census(model, ex, tok.pad_token_id)
    z = zscores(feats)
    per_block, load, base = thresholds(z)
    torch.save({"model": key, "features": feats, "meta": meta,
                "thresholds": {"per_block": per_block, "reviewer_load": load}}, out)
    rec = {"schema": "wsp.protocol3.clean-census/1", "model": key, "repo": repo, "revision": rev,
           "runin_sha256": sha256(runin), "windows": len(rows), **meta,
           "code_sha256": sha256(__file__), "device": env.device_description(),
           "census_file_sha256": sha256(out),
           "detectors": {d: list(fs) for d, fs in DETECTORS.items()},
           "flag_direction": "upper tail of robust z for every feature",
           "z_reference": "median and MAD of the block in the model being scored",
           "thresholds": {"per_block_q999_z": {f: [round(float(x), 6) for x in v] for f, v in per_block.items()},
                          "reviewer_load": load},
           "clean_base_rate": base,
           "d4_summary": {k: [round(float(torch.quantile(feats[k].flatten().double(), q)), 4)
                              for q in (0.5, 0.9, 0.99, 0.999, 1.0)]
                          for k in ("log_c_over_u", "log_c_over_u_excl0")}}
    rp = EXPERIMENTS / "receipts" / f"Protocol-3-clean-census-{key}.json"
    rp.write_text(json.dumps(rec, indent=2, sort_keys=True) + "\n")
    print(json.dumps({k: rec[k] for k in ("model", "positions_excl0", "use_capacity_ratio_max",
                                          "clean_base_rate", "d4_summary")}, indent=1)[:3000])
    print({d: v["threshold"] for d, v in load.items()})


if __name__ == "__main__":
    main()

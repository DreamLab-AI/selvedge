"""Run monitor.py's own envelope functions on selvedge-envelope's synthetic fixture and print match counts only.
Run from the private harness directory (CPU only): python xcheck_envelope_fixture.py <torch_fixture.json>.
Result on 2 December 2026, fixture torch_fixture.json sha256 eee90ac3da9ee25d0bd8cba89c4bebe7e022549dac817cc62cf95d3a41b995c1: 612 values matched, 0 mismatched.
Token scores use score_seqs's hook expression verbatim, since score_seqs itself needs a model."""
import json, struct, sys
sys.path.insert(0, ".")
import torch
import monitor as M
FIX = sys.argv[1]
d = json.load(open(FIX))
f64 = lambda h: struct.unpack(">d", bytes.fromhex(h))[0]
f32 = lambda h: struct.unpack(">f", bytes.fromhex(h))[0]
b64 = lambda x: struct.pack(">d", float(x)).hex()
b32 = lambda x: struct.pack(">f", float(x)).hex()
ok = {}; bad = {}
def chk(name, got, want):
    (ok if got == want else bad)[name] = (ok if got == want else bad).get(name, 0) + 1
for c in d["cases"]:
    T64 = lambda k: torch.tensor([[f64(h) for h in r] for r in c[k]], dtype=torch.float64)
    E = M.envelope_stored({"U_incl0": T64("u_incl0"), "w_norm": T64("w_norm")})
    if E is None:
        chk("envelope_refusal_case", "none", "none"); continue
    for r, row in zip(E.tolist(), c["envelope"]):
        for x, h in zip(r, row): chk("envelope", b64(x), h)
    direct = T64("direct")
    if bool((direct > 0).any()):
        rel, zero = M.recon_diff(E, direct)
        chk("recon_rel", b64(rel), c["recon_rel"]); chk("recon_zero", b64(zero), c["recon_zero"])
    for x, h in zip(E.median(dim=1).values.tolist(), c["median"]): chk("median", b64(x), h)
    den = M.denominators(E, "cpu")
    for r, row in zip(den.tolist(), c["denominators"]):
        for x, h in zip(r, row): chk("denominators", b32(x), h)
    named = {int(k): torch.tensor(v, dtype=torch.long) for k, v in c["named"].items() if v}
    for t, tok in enumerate(c["activations"]):
        st_all = torch.zeros(()); st_nm = torch.zeros(())
        for l, row in enumerate(tok):
            a = torch.tensor([f32(h) for h in row], dtype=torch.float32)
            ratio = a.abs().float() / den[l]                      # the hook's expression in score_seqs
            st_all = torch.maximum(st_all, ratio.amax(-1))
            J = named.get(l)
            if J is not None:
                st_nm = torch.maximum(st_nm, ratio[..., J].amax(-1))
        chk("scores_all", b32(st_all), c["scores_all"][t]); chk("scores_named", b32(st_nm), c["scores_named"][t])
    for tc in c["tau"]:
        sc = c["scores_all"] if tc["scores"] == "all" else c["scores_named"]
        tau, k, n = M.tau_for([torch.tensor([f32(h) for h in sc], dtype=torch.float32)], f64(tc["rate"]))
        chk("tau", b32(tau), tc["tau"]); chk("tau_k", k, tc["k"])
to = d["tau_only"]; s = torch.tensor([f32(h) for h in to["scores"]], dtype=torch.float32)
for tc in to["cases"]:
    tau, k, n = M.tau_for([s], f64(tc["rate"]))
    chk("tau_only", b32(tau), tc["tau"]); chk("tau_only_k", k, tc["k"])
    chk("tau_only_alarms", int((s >= tau).sum()), tc["alarms"])
print("match:", dict(sorted(ok.items()))); print("MISMATCH:", dict(sorted(bad.items())))

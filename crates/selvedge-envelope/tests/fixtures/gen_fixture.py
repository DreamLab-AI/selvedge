"""Generate torch_fixture.json: synthetic envelope arithmetic computed by PyTorch.

The Rust test tests/torch_fixture.rs reproduces every value bit for bit.
Synthetic data only, CPU only. Run it with any Python 3 interpreter that has
PyTorch installed:

    CUDA_VISIBLE_DEVICES="" python -I gen_fixture.py

Floats are written as IEEE bit patterns in lowercase hex: 16 digits for an
f64, 8 for an f32, so nothing depends on decimal formatting.

The functions below follow the reference definitions:
  envelope      E = U_incl0 / w_norm in f64; None if any w_norm == 0
  recon_diff    rel over direct > 0, zero over direct <= 0 (0.0 if none)
  denominators  med = E.median(dim=1).values (lower middle value),
                denom = (E + 0.01 * med[:, None]).float()
  token score   running torch.maximum from 0.0 of |a| / denom, f32
  tau_for       k = max(1, ceil(rate * N / 1000)); topk(scores, k).values[k-1]
"""

import json
import math
import os
import pathlib

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import torch  # noqa: E402

assert not torch.cuda.is_available(), "this generator must run on the CPU only"
torch.set_num_threads(1)
torch.set_flush_denormal(False)
torch.use_deterministic_algorithms(True)

SEED = 20261202
DELTA_FRAC = 0.01
CPU = torch.device("cpu")
GEN = torch.Generator(device=CPU).manual_seed(SEED)

M64 = (1 << 64) - 1
M32 = (1 << 32) - 1


def h64(t):
    """Nested lists of 16-digit hex bit patterns of an f64 tensor."""
    assert t.dtype == torch.float64
    bits = t.contiguous().view(torch.int64)
    if bits.dim() == 0:
        return format(int(bits.item()) & M64, "016x")
    return [h64(x) for x in t]


def h32(t):
    """Nested lists of 8-digit hex bit patterns of an f32 tensor."""
    assert t.dtype == torch.float32
    bits = t.contiguous().view(torch.int32)
    if bits.dim() == 0:
        return format(int(bits.item()) & M32, "08x")
    return [h32(x) for x in t]


def hfloat(x):
    """Hex bit pattern of a Python float."""
    return h64(torch.tensor(x, dtype=torch.float64))


def envelope(u, w):
    if bool((w == 0).any()):
        return None
    return u / w


def recon_diff(stored, direct):
    diff = (stored - direct).abs()
    pos = direct > 0
    rel = (diff[pos] / direct[pos]).max()
    zero = diff[~pos].max() if bool((~pos).any()) else torch.tensor(0.0, dtype=torch.float64)
    return rel, zero


def denominators(e):
    med = e.median(dim=1).values
    assert bool((med > 0).all()), "envelope median is zero in some block"
    return med, (e + DELTA_FRAC * med[:, None]).float()


def scores(acts, denom, named):
    """acts [T, L, n] f32; named None for all neurons, else {block: [indices]}."""
    ratio = acts.abs() / denom
    t = acts.shape[0]
    s = torch.zeros(t, dtype=torch.float32)
    for block in range(acts.shape[1]):
        if named is None:
            part = ratio[:, block, :]
        else:
            idx = named.get(block, [])
            if not idx:
                continue
            part = ratio[:, block, torch.tensor(idx, dtype=torch.long)]
        s = torch.maximum(s, part.max(dim=1).values)
    return s


def tau_for(s, rate):
    n = s.numel()
    k = max(1, math.ceil(rate * n / 1000))
    tau = torch.topk(s, k).values[k - 1]
    return k, tau, int((s >= tau).sum().item())


def rand(*shape):
    return torch.rand(*shape, generator=GEN, dtype=torch.float64)


def randn(*shape):
    return torch.randn(*shape, generator=GEN, dtype=torch.float64)


def make_case(name, u, w, acts, named, rates, zero_direct=True):
    e = envelope(u, w)
    assert e is not None
    # A direct recomputation: the stored envelope with small relative noise
    # and, unless zero_direct is False, two entries set to zero so that
    # `zero` is exercised. Without them `zero` takes its 0.0 default.
    direct = e * (1.0 + 3e-5 * randn(*e.shape))
    if zero_direct:
        direct[0, 0] = 0.0
        direct[-1, -1] = 0.0
    rel, zero = recon_diff(e, direct)
    med, denom = denominators(e)
    s_all = scores(acts, denom, None)
    s_named = scores(acts, denom, named)
    taus = []
    for rate in rates:
        for which, s in (("all", s_all), ("named", s_named)):
            k, tau, alarms = tau_for(s, rate)
            taus.append({"rate": hfloat(rate), "scores": which, "k": k, "tau": h32(tau), "alarms": alarms})
    return {
        "name": name,
        "blocks": u.shape[0],
        "neurons": u.shape[1],
        "u_incl0": h64(u),
        "w_norm": h64(w),
        "envelope": h64(e),
        "direct": h64(direct),
        "recon_rel": h64(rel),
        "recon_zero": h64(zero),
        "median": h64(med),
        "denominators": h32(denom),
        "activations": h32(acts),
        "named": {str(k): v for k, v in named.items()},
        "scores_all": h32(s_all),
        "scores_named": h32(s_named),
        "tau": taus,
    }


def case_odd():
    """Three blocks of seven neurons, magnitudes spread over decades."""
    u = rand(3, 7) * torch.exp(2.0 * randn(3, 7))
    w = rand(3, 7) + 0.1
    acts = (randn(40, 3, 7) * torch.exp(randn(40, 3, 1))).float()
    return make_case("odd_n7", u, w, acts, {0: [6, 1, 3], 2: [0], 1: []}, [1.0, 5.0, 20.0, 100.0, 333.3, 1000.0])


def case_even_ties():
    """Two blocks of eight; exact ties in the envelope and in the scores."""
    u = torch.tensor([[0.0, 2.0, 2.0, 3.0, 6.0, 1.5, 4.0, 2.0], [1.0, 1.0, 1.0, 1.0, 5.0, 5.0, 0.5, 8.0]], dtype=torch.float64)
    w = torch.tensor([[1.0, 1.0, 2.0, 1.0, 2.0, 0.5, 2.0, 1.0], [1.0, 2.0, 0.5, 1.0, 1.0, 1.0, 0.25, 4.0]], dtype=torch.float64)
    q = torch.randint(-12, 13, (50, 2, 8), generator=GEN).to(torch.float32) * 0.25
    return make_case("even_n8_ties", u, w, q, {1: [7, 0, 4], 0: [2, 5]}, [1.0, 10.0, 20.0, 50.0, 200.0, 1000.0])


def case_even_distinct():
    """Two blocks of six distinct values: the lower and upper middle values
    differ, so torch.median's lower-middle rule is visible."""
    u = rand(2, 6) * 10.0 + 0.5
    w = rand(2, 6) + 0.25
    e = u / w
    s = e.sort(dim=1).values
    assert bool((s[:, 2] != s[:, 3]).all())
    acts = (randn(40, 2, 6) * 8.0).float()
    return make_case("even_n6_distinct", u, w, acts, {0: [5, 0, 2], 1: [3]}, [1.0, 25.0, 100.0, 1000.0])


def case_magnitudes():
    """A tiny block (about 1e-30) and a huge one (about 1e30)."""
    u = torch.stack([(rand(5) + 0.5) * 1e-30, (rand(5) + 0.5) * 1e30])
    w = torch.stack([rand(5) + 0.5, rand(5) + 0.5])
    acts = torch.stack(
        [torch.stack([randn(5) * 3e-30, randn(5) * 3e30]) for _ in range(30)]
    ).float()
    return make_case("tiny_huge_n5", u, w, acts, {0: [4, 2], 1: [1]}, [1.0, 34.0, 100.0, 1000.0])


def case_single():
    """One block, one neuron."""
    u = torch.tensor([[7.0]], dtype=torch.float64)
    w = torch.tensor([[3.0]], dtype=torch.float64)
    acts = randn(12, 1, 1).float()
    return make_case("single_n1", u, w, acts, {0: [0]}, [1.0, 250.0, 1000.0], zero_direct=False)


def tau_only():
    """3,000 quantised scores with many ties, at rates where rate * N / 1000
    lands on or next to a whole number."""
    s = (torch.randint(0, 200, (3000,), generator=GEN).to(torch.float32) * 0.125)
    rates = [0.1, 0.7, 1.0, 1.0 / 3.0, 2.0 / 3.0, 1.1, 3.3, 5.0, 7.0, 20.0, 999.9, 1000.0]
    out = []
    for rate in rates:
        k, tau, alarms = tau_for(s, rate)
        out.append({"rate": hfloat(rate), "k": k, "tau": h32(tau), "alarms": alarms,
                    "rate_n_over_1000": hfloat(rate * 3000 / 1000)})
    return {"scores": h32(s), "cases": out}


def main():
    cases = []
    for make in (case_odd, case_even_ties, case_even_distinct, case_magnitudes, case_single):
        cases.append(make())
    doc = {
        "generator": "gen_fixture.py",
        "torch_version": torch.__version__,
        "seed": SEED,
        "delta_frac": hfloat(DELTA_FRAC),
        "cases": cases,
        "tau_only": tau_only(),
    }
    out = pathlib.Path(__file__).resolve().parent / "torch_fixture.json"
    out.write_text(json.dumps(doc, indent=1, sort_keys=True) + "\n")
    print(f"wrote {out} ({out.stat().st_size} bytes) with torch {torch.__version__}")


if __name__ == "__main__":
    main()

# selvedge-envelope

Per-neuron activation envelopes for a runtime watch on a served language
model: the `selvedge.envelope/1` record, its canonical text and SHA-256
digest, and the arithmetic that turns an envelope and one token's activations
into a score, and an operating point into a threshold.

An envelope `E[l][j]` is the largest absolute activation MLP neuron `j` of
block `l` reached on a benign calibration corpus. A token's score is the
largest `|a| / (E + delta_frac * median)` over the watched neurons. A score
is a measurement of how far activations went beyond the calibration corpus;
it carries no judgement about the token, the model or the corpus.

## Example

```rust
use selvedge_envelope::{tau_for, Values, Watchlist, DELTA_FRAC};

// A census of one block with two neurons: largest activations and the norms
// of the matching down-projection columns.
let values = Values::from_census(&[vec![6.0, 8.0]], &[vec![2.0, 4.0]])?;
assert_eq!(values.blocks(), &[vec![3.0, 2.0]]);

// Score one token against the envelope, then set a threshold so that one
// benign token in 1,000 reaches it.
let denominators = values.denominators(DELTA_FRAC)?;
let score = denominators.score(&Watchlist::all(), &[vec![0.5f32, 4.0]])?;
let threshold = tau_for(&[0.1, 0.2, score], 1.0)?;
assert!(threshold.alarms(score));
# Ok::<(), selvedge_envelope::Error>(())
```

## What it holds

- `Envelope`: parse, validate and write the record as canonical JSON,
  and compute its SHA-256 digest.
- `Values`, `ReconDiff`, `Denominators`, `Watchlist`: envelope construction from a census,
  the direct-recomputation check, and token scoring.
- `tau_for` and `Threshold`: an operating point as a rate per 1,000 benign
  tokens.
- `Device` and `comparability`: the hardware and numeric settings a record
  was computed with, and what can be said when it is scored elsewhere.

The arithmetic reproduces a PyTorch reference bit for bit. The cross-check is
`tests/torch_fixture.rs`, against a synthetic fixture written by
`tests/fixtures/gen_fixture.py`.

## Floats are bit patterns

Every float in a record is written as the 16 lowercase hex digits of its
IEEE 754 binary64 bit pattern (`3.0` is `"4008000000000000"`), not as a
decimal JSON number. The text round-trips to exactly the same 64 bits, so a
record's digest never moves. `-0.0` and `+0.0` have different spellings and a
NaN keeps its payload, so the encoding never rewrites a value; where the
format forbids one (NaN, infinities, negative zero among envelope values),
validation refuses the exact value written. And the spelling does not depend
on the serialiser: decimal text differs between serde_json releases and
between languages, while a bit pattern is the same everywhere (in Python,
`struct.pack(">d", x).hex()`).

## Limits

- The crate does not compute activations. A census, and every token's
  activations, come from the caller.
- A recomputed envelope agrees with a stored one to about 2e-16 relative on
  the card that computed it, differs by up to about 3e-3 relative on another
  card of the same architecture, and by up to about 1e-2 across
  architectures. The figures were measured by the authors over 54 envelopes on
  two NVIDIA RTX 6000 Ada cards and one RTX A6000, float32 with TF32 off and
  matmul precision `highest`; the measurement is not included in this
  repository. No other settings were measured. Recompute an envelope on the
  hardware that will score against it.
- The GPU table behind `comparability` is closed and lists those two cards
  only. Any other card is compared by `compute_capability`, or reported as
  unknown.
- A score is not a detection. A score above threshold says activations went
  further than the calibration corpus took them, and nothing more.

The specification is
[`docs/envelope-spec.md`](https://github.com/DreamLab-AI/selvedge/blob/main/docs/envelope-spec.md).
The format is a draft and may change before 1.0.

## Licence

MIT or Apache-2.0, at your option.

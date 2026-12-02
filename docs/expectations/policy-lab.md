# Experiment-policy expectations

These are the behaviours `selvedge-policy` and `selvedge policy check` promise
for `selvedge.policy/1` documents. Each names the counterexample it rules out
and the test that holds it in place. The tests are in
`crates/selvedge-policy/src/lib.rs`. A validated policy is internally
consistent and has a stable digest. That says nothing about whether the policy
is effective or wise.

## SEL-POL-001 · Position-conditioned policies cannot masquerade as weight edits

| Field | Record |
|---|---|
| Behaviour | A policy using a static weight carrier is rejected if it exempts position zero while masking other positions. Runtime activation policies may declare that exemption. |
| Why it matters | Zeroed weight columns act on every position alike. Accepting this combination would make claims of withdrawal, and of equivalence with a file patch, false. |
| Evidence | Rust unit tests and command-line tests. |
| In scope | `selvedge.policy/1` parsing and cross-field validation. |
| Out of scope | Whether exempting position zero is effective. |
| Counterexample | `carrier=static_weight` with `positions=exclude_first_exempt_first` validates. |
| Test | `rejects_position_conditioning_for_a_static_weight_edit` |

## SEL-POL-002 · Sparse stealth budgets name the payload and the hiding surface

| Field | Record |
|---|---|
| Behaviour | A payload-subset budget records a positive payload size, sample count, quantile, KL budget and candidate surface. A finite surface cannot be smaller than the payload. |
| Why it matters | The number of neurons an edit touches and the number available to hide it in are different quantities, and a budget that conflates them cannot be interpreted. |
| Evidence | Rust unit tests, and JSON Schema validation where a validator is available. |
| In scope | Internal consistency and canonical digest identity. |
| Out of scope | Whether KL costs add up across neurons, and whether random subsets model an adaptive attacker. Those are questions for an experiment. |
| Counterexample | A ten-neuron payload over an eight-neuron surface validates. |
| Test | `rejects_a_payload_larger_than_its_surface` |

## SEL-POL-003 · Policy identity does not depend on JSON presentation

| Field | Record |
|---|---|
| Behaviour | Equal policy values with different whitespace or object-key order produce the same SHA-256. Any change to a field changes the canonical document. |
| Why it matters | A record that cites a policy must bind the policy, not an editor's formatting of it. |
| Evidence | Rust unit tests and the digest printed by `selvedge policy check`. |
| Counterexample | Reformatting a policy changes its digest. |
| Test | `canonical_digest_ignores_object_key_order_and_whitespace` |

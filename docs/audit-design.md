# Design: auditing weights for edits nobody declared

**Status: step 1 is implemented per tensor, without the cross-projection comparison it describes; step 2 is implemented. Both are statistics in `selvedge-audit`. Steps 3 to 5 are design only.** Nothing here is a detector. The implemented scans report numbers and rankings with no thresholds, because what is ordinary has not yet been measured on clean public checkpoints. A scan supplies evidence about a file. It gives no assurance against an edit built to evade these probes.

## The problem

In November 2026 the paper *Lazare, veni foras: Reprogramming Dormant Neurons to Backdoor AI Agents* ([arXiv:2611.15118](https://arxiv.org/abs/2611.15118)) showed that rewriting six or seven neurons in the last feed-forward block of a language model is enough to make an agent emit a chosen command when a chosen string appears in its context. On a 27-billion-parameter model the authors report the command firing on 83.7% of triggered trajectories, never on untriggered ones, with a mean change in benign next-token distributions of about 0.002 nats.

The neurons are picked because the model barely uses them on ordinary inputs. "Dormant" here describes behaviour. It does not mean the weights are small.

A file digest cannot see this. If the edit is in the release you downloaded, the manifest matches. The question for an audit is different: does this file hold capacity that ordinary traffic never uses and that would write something decisive if it were ever switched on?

## What can be measured

### 1. Difference from a declared base, weights only

Many checkpoints and all adapters name the model they derive from. Rewriting *k* neurons changes *k* rows of the gate and up projections and *k* columns of the down projection, so the change has rank at most *k* and is concentrated on those indices.

For a low-rank adapter, take the norm per neuron of the product of its two factors for each feed-forward projection. The product need not be formed: its norms and singular values follow from two small matrices the size of the adapter's rank. For a full checkpoint, do the same on the difference from the base. Report how much of each module's change sits on its top few neurons, and whether the same indices lead in all three projections of a block. Ordinary fine-tuning is expected to spread its change widely. That expectation needs measuring on clean adapters before it is relied on.

A diff is meaningful only between files in the same numeric format. Two quantisers produce different values from identical weights, and that noise lies on every tensor.

A diff also cannot see an edit made to the base itself, or to a model that names no base.

### 2. Static features, weights only, no base

The construction leaves marks on the edited neuron: its gate and up rows point the same way, its down column lines up with one token's direction in the output head, and the column is large. The paper builds a detector from features of this kind. Computing them for every neuron in the last block gives a distribution in which an outlier can be seen. Neurons in a clean model that promote a single token are common, so the false-positive rate on clean checkpoints has to be established first.

### 3. Capacity against use, with activations

With a forward pass over benign prompts, record for each neuron the largest contribution it actually makes, and compare it with the contribution its weights would allow. A neuron that could write strongly and never does is a candidate. This census covers every block, where the published attack and detector look only at the last.

### 4. Silencing the quiet pool

Before asking which quiet neurons are suspicious, measure what it costs to zero all of them. If silencing the least-used neurons of a block costs almost nothing on benign tasks, that is a cheap mitigation for this family of edit, and selective detection has to justify itself on cases the blanket misses. The idea is dormancy pruning ([arXiv:1805.12185](https://arxiv.org/abs/1805.12185)), which was devised for image classifiers and can be evaded by an attacker who places the edit in neurons the model uses. Zeroing itself is a declared edit that `selvedge-edit` can apply exactly; choosing which neurons to zero needs activations.

### 5. Probes that need no trigger

- **Stimulate** a candidate and read which token it promotes.
- **Read a cluster**: stimulate each member of a flagged group. A reviewer can judge a set of tokens such as a downloader, a URL fragment and a shell without knowing their order.
- **Reset** candidates to the base values where a base exists, and measure the benign cost.

## Controls an honest evaluation needs

- Clean checkpoints from several publishers, to count false positives.
- Edits of matching size made at random to equally quiet neurons, to show a detector responds to the construction and not to any change.
- Blind assignment: the party that prepares the test files is not the party that audits them.
- A held-out family of edit that the detector was not tuned on, such as an earlier block or an edit spread across blocks.
- The same files after quantisation, to see whether both the edit and the detector survive.
- A stop rule: if clean models put more candidates in front of a reviewer than they can read, the method has failed and that result is recorded.

Positive controls carry an inert marker, never a command, and are kept away from any system that can run tools.

## What Selvedge implements

| Step | Command | What it reports |
|---|---|---|
| 1, two files | `selvedge audit delta` | For each tensor that differs: which rows and columns changed, a bound on the rank of the change, its norms, and its singular values when the changed part is small. |
| 1, an adapter | `selvedge audit adapter` | For each target: rank, scale, norms of the implied update per row and column, and spectral statistics. |
| 2 | `selvedge audit census` | For each feed-forward block: per-neuron norms, the cosine between gate and up rows, robust z-scores and the leading neurons by each. Optionally, how closely chosen output columns line up with rows of an embedding. |

`census` and `delta` read single rows and columns without decoding whole tensors; `adapter` decodes both small factors of each target. All three work for the F32, F16, BF16, F64, Q8_0 and integer types. That covers adapters and 8-bit checkpoints. Other quantised types are listed and hashed but not yet decoded. No GPU and no machine-learning framework is needed.

The command-line tool wraps each report as canonical JSON `{"schema": "selvedge.audit/1", "kind": "delta" | "adapter" | "census", "inputs": [{"role", "root_sha256", "file_sha256"}], "report": {…}}`, with role `base`, `candidate`, `adapter` or `file`. It records no file paths and writes non-finite numbers as `null`.

No command yet compares whether the same neuron indices lead in the gate, up and down projections of a block; read that from the per-tensor rankings. Steps 3 to 5 need a forward pass with access to activations, which Selvedge does not provide. See the [roadmap](../ROADMAP.md).

The published attack and the features above concern edits to a few neurons of one block. A backdoor introduced by training is typically spread across many blocks, and these scans are not designed for it.

## Limits

An attacker who knows these features can try to defeat them: untie the gate and up rows, spread the write over more neurons, or place the edit in an earlier block. Results on one family of edit do not transfer to another. Limits on what an agent may execute, logging of commands and approval for consequential actions remain necessary whatever an audit reports.

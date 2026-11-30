# Design: auditing weights for edits nobody declared

**Status: design only. None of this is implemented.** It is published so that the approach can be criticised before code exists. A scan built from it would supply evidence about a file. It would give no assurance against an edit built to evade these probes.

## The problem

In November 2026 the paper *Lazare, veni foras: Reprogramming Dormant Neurons to Backdoor AI Agents* ([arXiv:2611.15118](https://arxiv.org/abs/2611.15118)) showed that rewriting six or seven neurons in the last feed-forward block of a language model is enough to make an agent emit a chosen command when a chosen string appears in its context. On a 27-billion-parameter model the authors report the command firing on 83.7% of triggered trajectories, never on untriggered ones, with a mean change in benign next-token distributions of about 0.002 nats.

The neurons are picked because the model barely uses them on ordinary inputs. "Dormant" here describes behaviour. It does not mean the weights are small.

A file digest cannot see this. If the edit is in the release you downloaded, the manifest matches. The question for an audit is different: does this file hold capacity that ordinary traffic never uses and that would write something decisive if it were ever switched on?

## What can be measured

### 1. Difference from a declared base, weights only

Many checkpoints and all adapters name the model they derive from. Rewriting *k* neurons changes *k* rows of the gate and up projections and *k* columns of the down projection, so the change has rank at most *k* and is concentrated on those indices.

For a low-rank adapter, form the product of its two factors for each feed-forward projection and take the norm per neuron. For a full checkpoint, do the same on the difference from the base. Report how much of each module's change sits on its top few neurons, and whether the same indices lead in all three projections of a block. Ordinary fine-tuning is expected to spread its change widely. That expectation needs measuring on clean adapters before it is relied on.

A diff is meaningful only between files in the same numeric format. Two quantisers produce different values from identical weights, and that noise lies on every tensor.

A diff also cannot see an edit made to the base itself, or to a model that names no base.

### 2. Static features, weights only, no base

The construction leaves marks on the edited neuron: its gate and up rows point the same way, its down column lines up with one token's direction in the output head, and the column is large. The paper builds a detector from features of this kind. Computing them for every neuron in the last block gives a distribution in which an outlier can be seen. Neurons in a clean model that promote a single token are common, so the false-positive rate on clean checkpoints has to be established first.

### 3. Capacity against use, with activations

With a forward pass over benign prompts, record for each neuron the largest contribution it actually makes, and compare it with the contribution its weights would allow. A neuron that could write strongly and never does is a candidate. This census covers every block, where the published attack and detector look only at the last.

### 4. Silencing the quiet pool

Before asking which quiet neurons are suspicious, measure what it costs to zero all of them. If silencing the least-used neurons of a block costs almost nothing on benign tasks, that is a cheap mitigation for this family of edit, and selective detection has to justify itself on cases the blanket misses.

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

## What Selvedge would contribute

The reader in `selvedge-tensor` already reads single rows and columns of a matrix without decoding the whole tensor, for the F32, F16, BF16, F64, Q8_0 and integer types. That covers adapters and 8-bit checkpoints, which is what steps 1 and 2 need first. Other quantised types are listed and hashed but not yet decoded. Those two steps require no GPU and no machine-learning framework. Steps 3 to 5 need a forward pass with access to activations, which is outside this repository today. See the [roadmap](../ROADMAP.md).

## Limits

An attacker who knows these features can try to defeat them: untie the gate and up rows, spread the write over more neurons, or place the edit in an earlier block. Results on one family of edit do not transfer to another. Limits on what an agent may execute, logging of commands and approval for consequential actions remain necessary whatever an audit reports.

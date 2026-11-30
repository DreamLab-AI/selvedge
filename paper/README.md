# Use It or Lose It: task-scoped neuron allowlists against dormant-neuron backdoors

**Status: scaffold, 30 November 2026. No experiment has been run and the paper reports no result.**
Sentences marked `[PLAN]` in `main.tex` describe work to do.

The paper has two jobs: an arXiv paper in its own right, and the worked use case for the
[Selvedge](https://github.com/DreamLab-AI/selvedge) toolkit.

## Thesis

A backdoor written into neurons that ordinary inputs never use
([arXiv:2611.15118](https://arxiv.org/abs/2611.15118)) can be removed without finding it. A
deployment records which feed-forward neurons its task uses on trusted traffic and zeroes the
rest. The mask starts full; a neuron leaves it only by firing often enough. With several tasks
there is one mask per task, switched per request by the caller. The case is strongest for
specialist deployments: a narrow input distribution (high specificity) driving consequential
actions (critical path).

Prior work this paper builds on: *Owned Edits to a Shared Decision Rule*
([arXiv:2611.15917](https://arxiv.org/abs/2611.15917)) and its defence companion
([alphaXiv](https://www.alphaxiv.org/abs/2611.owned-edits-for-defence)). Those papers bound what
a declared edit can add to a model; this one bounds what the base checkpoint can keep. A task
mask is treated as an owned edit: declared, recomputed by the accepting side, exactly
withdrawable.

The disclosure decision for this paper, and the recorded dissent, are in
[`DISCLOSURE.md`](DISCLOSURE.md).

## Build

    latexmk -pdf main.tex

Once measurements exist, results are rendered from a ledger rather than typed into the text.

## Critical path

Each gate must pass before the next starts. A failed gate is reported, not worked around.

| Gate | What must be true | Needs | Stops the paper if |
|---|---|---|---|
| G0 Toolkit | Selvedge patches zero neurons exactly on the test model; ledger records each mask | `selvedge-edit`, `selvedge-ledger`, `selvedge-audit` (built) | — |
| G1 Protocol | Thresholds, margins, data splits and stopping rule written down and dated | Advisor review | — |
| G2 Recording | Per-neuron firing statistics recorded on a small open model, checked against a second implementation on one block | Instrumented runner (not built) | Recording cannot be validated |
| G2b Separation (cheap stop) | On an unedited model, a large share of the neurons a generic dormancy mask keeps, and that matter least on generic text, are masked by the task mask at equal task quality, worst slice included | G2, task sets | The share is small: task scoping adds little over generic pruning |
| G3 Planted control | An inert-marker control built as in the published attack fires on its trigger and not otherwise | Disposable harness; construction and benchmark published | A working control cannot be built |
| G4 Removal | For the published-style control: curves of marker survival against benign cost for the task mask and every baseline. Stage 1 last block; stage 2 all blocks, staged backwards | G2, G3 | The task mask cannot remove it at any tolerable cost |
| G4b Task scoping (decisive) | For a control placed in neurons that generic text uses moderately: the task mask beats the generic-text dormancy mask at equal cost, with the task-quality cost of the removal reported, not assumed free | G4 | If it does not, the paper becomes a benchmark of dormancy pruning on LLMs |
| G4c Fine-pruning-aware | Masking followed by a clean fine-tune on trusted task data is measured against a pruning-aware control; resistance to the combined procedure is claimed only where shown | G4, trusted fine-tune data | — (a negative bounds the claim, it does not stop the paper) |
| G5 Cost and specificity | Saturation curves and task quality for three narrow tasks and one broad control | Task sets | No task saturates |
| G6 Task switching | Per-request masks match dedicated masked checkpoints | Masked inference in the runner | — (the paper can ship with the shared mask only) |
| G7 Adaptive attacker | The defence-aware attack is measured and reported, whichever way it goes | G3 | — |
| G8 Scale | A reduced matrix on the large 8-bit checkpoint | Compute time | — |

G4b is the result the paper stands on. G4 alone would only restate dormancy pruning, because
neurons dormant on generic text are dormant on a narrower task almost by construction.

Route (advisor review, 30 November 2026): G2 to G4b run in PyTorch with forward hooks on a small
open model, CPU only. Selvedge supplies file digests, zeroing patches and the ledger, and G0
requires the patched file and hook masking to give identical logits. An instrumented native
runner is deferred. Task switching stays in the paper as design, with its measurement as G6.

## External review

[`REVIEW-neon-2026-11-30.md`](REVIEW-neon-2026-11-30.md) is a referee-style review of the first
scaffold by a model from a different family (Gemini 4 Neon, high effort). Verdict: proceed with
named changes. Adopted: the separation gate G2b, which needs no planted control; admission on a
scale-invariant write measure, evaluated on a completed run-in; specificity defined by what the
task needs and not by a firing threshold; rare-event strata and worst-slice reporting; staged
all-block masking as a primary result; a stealth budget on the A2 attacker. The reviewer's call
for a released benchmark of planted checkpoints was first declined and is now adopted (operator
decision, 30 November 2026): an inert-marker benchmark of a small model with a partly sealed
answer key, **and the attack method published in full** — threat model, selection criterion,
stealth budget, construction and protocol — so the result is reproducible and the community can
prepare. The only artefact kept private is a fitted allowlist for a widely deployed model. A
cross-vendor consultant argued for staged, controlled-access release of the construction code
rather than open release; that view is recorded as a dissent in the disclosure decision record
([`DISCLOSURE.md`](DISCLOSURE.md)). The separation result on unedited models stays, and an
independent party is still planned to build further controls and reconstruct the decisive test.

## Experimental setup

The recorder and masks run in PyTorch with forward hooks, CPU only, on small open models with a
gated, bias-free feed-forward block (SiLU gate; separate gate, up and down weights; no MLP bias),
so the method matches the architecture of the larger checkpoints it is meant to protect.

| Role | Model | Layers | Hidden / MLP width | MLP neurons |
|---|---|---|---|---|
| First | `Qwen/Qwen3-0.6B` | 28 | 1024 / 3072 | 86,016 |
| Second | `Qwen/Qwen3.5-0.8B` | 24 | 1024 / 3584 | 86,016 |
| Scale | a 27B 8-bit checkpoint of the same family | 65 | 5120 / 17408 | 1,131,520 |

All dimensions were read from each model's own config and tensor headers; all are Apache-2.0.
A second-moment cross-check for the recorder is available from llama.cpp's `llama-imatrix`, which
writes the per-neuron sum and sum of squares of each `ffn_down` input.

## Rules for this paper

- Planted controls carry an inert marker that announces itself, and are built in a disposable
  harness during development.
- **The method is published in full** (operator decision, 30 November 2026): threat model, the
  neuron-selection criterion for each attacker strength A1–A3, the stealth budget, the
  construction procedure and the evaluation protocol. A defence paper publishes the attack it is
  measured against, so the result is reproducible and the community can prepare. Reasoning and
  the recorded cross-vendor dissent are in [`DISCLOSURE.md`](DISCLOSURE.md).
- Released as a benchmark, assembled deliberately and not as a by-product of experiments:
  checkpoints of one small open model (licence must permit redistributing modified weights),
  mixing unedited copies, inert-marker copies and norm-matched random edits. Each file has a
  Selvedge manifest; each edit is a Selvedge patch against the base; each edited file says it is
  edited in its name and model card.
- Answer key: published for an open subset. For the sealed subset, publish the SHA-256 of the
  key at release and the key at a stated later date.
- **The one artefact kept private**: an allowlist fitted to a widely deployed model on a real
  task, and any edited copy of such a model. The method for building one is public; the fitted
  mask for a production model is not.
- Until the benchmark is assembled deliberately, shared memory holds digests only, and planted
  files stay out of any serving directory and away from agents with tools.
- Nothing is cited until it has been checked against its primary record.
- No claim that the defence detects anything or certifies a model as safe.

## References

A page-level prior-art check was run on 30 November 2026: every id below was read on its arXiv
abstract or HTML page, not from a search snippet. Author lists in `refs.bib` still carry a
"to confirm" note where only surnames were legible; confirm given names against the primary
record before submission.

**In `refs.bib` and cited in `main.tex`:** 2611.15118 (Lazarus), 1805.12185 (Fine-Pruning),
2611.15917 and the alphaXiv defence companion (prior work), 2510.07985 (Egashira, the LLM
pruning-aware attacker — the A2 precedent), 2607.19894 (DeCNIP), 2603.13461 (Li & Kim,
purification), 2604.27115 (Siam, task-specific neurons), 2403.01267 (Pochinkov & Schoots,
selective pruning), 2306.11695 (Wanda), 2301.00774 (SparseGPT), 2204.06974 (Goldwasser et al.,
undetectable backdoors).

**Page-verified, available to cite when the related-work section is finished:** 2602.06887
(ProtoPurify, needs clean/backdoored model pairs), 2508.20032 (attention-head pruning for LLM
backdoor defence), 2110.14430 (Adversarial Neuron Pruning), 2305.11627 (LLM-Pruner), 2005.07683
(Movement Pruning), 2110.01786 (MoEfication), 2310.17157 (Deja Vu — id now resolved), 2012.14913
(FFN as key-value memories), 2104.08696 (Knowledge Neurons), 1811.03728 (Activation Clustering),
1811.00636 (Spectral Signatures), 2401.05566 (Sleeper Agents), 2406.04313 (Circuit Breakers),
2402.05162 (brittleness of safety alignment under pruning), 1802.10026 and 2005.00060 (mode
connectivity), 2101.05930 (Neural Attention Distillation), 2602.15195 (weight-space detection of
LoRA backdoors), 2608.02271 (Z-PEFT), 2501.05248 (coding-specific sub-models).

**Corrected — mis-described in the earlier draft, cite only with the right scope:**

| Id | What it actually is | Earlier error |
|---|---|---|
| arXiv:2305.14876 | Reconstructive Neuron Pruning — an **image-classifier** method | The "benchmarks where dormancy pruning is weakest" claim is not in it |
| arXiv:2405.17746 | Rethinking Pruning for Backdoor Mitigation (ONP) — **image classifier**, graph network + RL | Same unsupported claim |
| arXiv:2605.13214 | Backdoor Channels Hidden in Latent Space — **ResNet / ViT image classifiers** | Not the "undetectable backdoors" paper; that is 2204.06974 (Goldwasser) |
| arXiv:2604.08844 | Spectral Geometry of LoRA Adapters — about **DPO drift / harmful compliance** | Not LoRA backdoor detection; drop or re-scope |
| arXiv:2610.07334 | Weight Oracles — an LLM reading raw weights, **not LoRA-specific** | Mis-grouped under LoRA detection |

**Snippet-only — not to be cited until a page read:** Lethe (USENIX Security 2026, no id
confirmed), the OpenReview domain-subnetwork paper (no id), the ETH "all-in-one" transformation
attack. Neural Sentinel (arXiv:2611.28543) was read as a PDF; its Phi-2 activation-pruning
numbers must be confirmed in the PDF before being quoted, so it is not yet cited.

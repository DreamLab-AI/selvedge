# Disclosure decision: publishing the adaptive-attack method

**Status.** Decided 30 November 2026. Decision authority: the paper's author. This record is the
reasoning and the recorded dissent, so a later session does not re-open a settled question.

## Context

The paper proposes a defence (a fail-closed, task-scoped neuron allowlist) against a published
backdoor that rewrites a few dormant feed-forward neurons (arXiv:2611.15118). The defence is
measured against an adaptive attacker: a *pruning-aware* attacker (strength A2) that plants its
payload in neurons which are moderately active on generic data, so that activation-based pruning
and generic dormancy masks cannot remove it without a benign cost. That attacker is the decisive
test (gate G4b). The question was what of the attacker to publish.

An earlier draft withheld the construction code, the seeds and any recipe for the adaptive
attacker beyond its threat-model description, releasing only the defence, the protocol, the
measurements and an inert-marker benchmark.

## Decision

Publish the method in full:

- the threat model and the attacker's knowledge and access for each strength A1–A3;
- the neuron-selection criterion that defines the pruning-aware attacker;
- the stealth budget that bounds it;
- the construction procedure and the evaluation protocol.

Release an inert-marker benchmark of a small open model (mixed unedited, inert-marker and
norm-matched random edits), with the answer key published for an open subset and sealed by a
published digest for the rest.

The reasoning: a defence paper is strengthened, not protected, by an adaptive attack a reader can
inspect and reproduce; exposure lets the defender community prepare; and the central idea
("plant in neurons the task still uses") is low in novelty — it surfaced independently in review,
so withholding buys little. The payload throughout is an inert marker, which bounds the harm of
the construction.

**The one artefact kept private** is an allowlist fitted to a widely deployed model on a real
task, together with any edited copy of such a model. The method for building an allowlist is
public; a fitted mask for a specific production deployment names the neurons that deployment
would zero, and is not.

## Recorded dissent (cross-vendor consultant, high effort)

An independent reviewer from another model family recommended **staged disclosure** rather than
open release of the construction code:

- publish now: threat model, selection rationale, constraints, attack budgets, protocol,
  uncertainty, failure cases, the defence and the inert benchmark;
- provide the construction code, exact configurations and seeds to vetted researchers under
  published access criteria, and seek independent reconstruction of the decisive test rather than
  only a rerun of released checkpoints;
- initially gate only any general-purpose construction or tuning machinery that demonstrably
  lowers the difficulty of building a reliable, stealthy, mitigation-resistant backdoor;
- set a dated reassessment to broaden release once independent assessment finds little capability
  beyond public methods.

The reviewer held that the low novelty of the *idea* does not settle the release of a *working
recipe*; the deciding evidence should be the recipe's incremental capability and the availability
of independent scrutiny. It noted established precedent for publishing adaptive-attack
construction in this subfield (Fine-Pruning, Sleeper Agents, and comparable LLM backdoor-defence
repositories).

This dissent is recorded, not adopted: the decision is to publish the method in full. Nothing is
released by this decision today — the paper is a scaffold and no construction code has been
written — so preparing the released code and benchmark is part of running the experiment, not a
reopening of the release question.

## Technical points folded into the paper regardless of the disclosure call

Two cautions from the review strengthen the paper and were adopted:

1. **Pruning-aware is not fine-pruning-aware.** Fine-Pruning showed that a clean fine-tune *after*
   pruning can undo an attack built to survive pruning. This defence does no fine-tuning, so that
   recovery is not open to it; a separate arm masks and then fine-tunes on trusted task data, and
   resistance to the combined procedure is claimed only where measured. Added as gate **G4c**.
2. **Activity is not survival, and removal is not free.** Moderate activity on generic text does
   not establish survival under a task-scoped allowlist, and does not by itself prove that
   removing those neurons costs little task quality. Both are measured, not assumed. Added to
   gate **G4b**.

## What this repository still never contains

The method and the inert-marker benchmark are published; the development harness and its working
files are not. This repository never contains: planted-control construction code or seeds written
outside the disposable harness, triggers or neuron indices except as part of a published
benchmark answer key, a fitted allowlist or edited copy of a widely deployed model, or any real
model digest, host address or private deployment detail.

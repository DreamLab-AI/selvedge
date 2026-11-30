### 1. Three Objections Most Likely to Sink the Paper

1. **Last-block-only evasion:** Masking only the last MLP fails trivially against an A2 attacker using block $L-1$ or attention/embeddings. Treating all-block masking as a side cost study is indefensible. *Answer:* Make staged all-block masking primary, or restrict security claims explicitly to last-layer edits.
2. **Critical-path tail-risk paradox:** Frequency-based fail-closed masking zeroes rarely fired neurons. Yet rare inputs (anomalies, edge-case errors) are precisely the critical-path events a specialist must catch; dropping them causes silent failure, not benign loss of general ability. Polysemanticity may also prevent narrow saturation. *Answer:* Report rare-class/long-tail recall and worst-slice accuracy across mask sizes, not only mean KL or aggregate score.
3. **Fine-Pruning incrementalism + unverifiable A2:** Zeroing task-inactive neurons is Fine-Pruning's pruning step plus a routing table; "fail-closed allowlist" is largely reframing. With Lazarus's repo 404 and all attack code, checkpoints, and A2 recipes withheld, reviewers cannot rule out a strawman A2. *Answer:* Add an attack-agnostic overlap test (Section 3) and release a reproducible inert-marker benchmark or independent red-team evaluation.

### 2. Formal Errors and Unsupported Steps

- **Model equation ([main.tex](main.tex#L76-L81)):** $\sigma(0)=0$ fails for sigmoid GLU ($\sigma(0)=0.5$); zeroing $W_{\mathrm{up}}$ rows or $W_{\mathrm{down}}$ columns silences neuron $j$ unconditionally. Re-quantizing asymmetric/K-quant weights can break exact zeroing; $g_j,u_j$ are undefined; $c_j(t)$ omits residual norm $\|x_t\|_2$ and final RMSNorm.
- **Admission (Def. 1):** "Rate $\ge\theta$ over at least $n_{\min}$ positions" is ambiguous. Worse, rate $\text{count}_j(T)/T\ge\theta$ is **non-monotone** in $T$—neurons can re-enter the mask, contradicting the abstract. The `[PLAN]` fallback to $|a_j|$ fails via exact rescaling symmetry: $(u_j,d_j)\mapsto(\lambda u_j,\lambda^{-1}d_j)$ leaves $\mathrm{MLP}(x)$ identical while inflating $|a_j|$ arbitrarily ($c_j$ is invariant). Shared system prompts trivially pass "$m$ independent sessions."
- **Specificity (Def. 2) & Hyp. 4:** Non-monotonicity means checking $|A_k(T)|$ growth $<\epsilon$ misses shrinkage and set churn (use symmetric difference). Worse, for fixed $\theta>0$, by LLN **general chat also saturates** at $\{j:\Pr(c_j>\tau)\ge\theta\}$; spreading activation thinly across topics can leave *fewer* neurons above $\theta$, giving chat *higher* apparent specificity than narrow tasks. Hyp. 4 fails as written.
- **Rank (Prop. 1):** Trivial, and "rank-$r$ carries at most $r$ masked neurons" is **false**: rank caps at $d<n$, so rank $d$ zeros all $n$ rows (and dependent rows need rank $<|S|$). Also a strawman carrier.
- **$(1-p)^P$:** Assumes uniform independent masking and zero redundancy; partial emission still occurs when one neuron is masked (as Hyp. 1 acknowledges), and $c$-way redundancy yields $(1-p^c)^P$.
- **Last block only:** Indefensible as the main security result (Objection 1).

### 3. The Decisive Test (A2) and a Cleaner Alternative

A2 is **ill-posed and internally tense**. "Moderate use on generic text" is unquantified, overwriting active neurons risks generic-benchmark drift (breaking stealth), and a pruning-aware attacker need not stay in the last block.

*Cleaner decisive experiment:* (1) **Attack-agnostic pre-gate:** On clean models, measure what share of low-KL-impact neurons retained by the generic dormancy mask (the stealthy A2 pool) are zeroed by the task mask at equal task quality; small separation falsifies task scoping before planting anything. (2) **Stealth-constrained A2:** Bound A2 formally by a generic-benchmark KL/accuracy budget and generic-pruning survival rate under staged multi-block masking.

### 4. Missed Prior Work

- **Task-specific pruning/sparsity:** Wanda (`arXiv:2306.11695`, an unnamed baseline here); SparseGPT (`arXiv:2301.00774`); LLM-Pruner (`arXiv:2305.11627`); Movement Pruning (`arXiv:2005.07683`); MoEfication (`arXiv:2110.01786`); Deja Vu contextual sparsity (Liu et al., ICML 2023; ID uncertain); FFN KV-memories (`arXiv:2012.14913`); Knowledge Neurons (`arXiv:2104.08696`).
- **Activation allowlisting/monitors:** Activation Clustering (`arXiv:1811.03728`); Spectral Signatures (`arXiv:1811.00636`); NIC invariants (Ma et al., NDSS 2019; ID uncertain); Sleeper Agents (`arXiv:2401.05566`) and linear-probe monitors (MacDiarmid et al., 2024); Circuit Breakers (`arXiv:2406.04313`); safety-neuron pruning brittleness (`arXiv:2402.05162`).
- **Mode connectivity:** Garipov et al. (`arXiv:1802.10026`) and **Zhao et al. (ICLR 2020, `arXiv:2005.00060`)**, purifying backdoors on clean data without a reference model.
- **Neuron purification & limits:** Channel Lipschitzness Pruning (Zheng et al., ECCV 2022; ID uncertain); NAD (`arXiv:2101.05930`); BEEAR (Zeng et al., EMNLP 2024; ID uncertain); latent-separability critique (Qi et al., ICLR 2023; ID uncertain); undetectable backdoors (Goldwasser et al., FOCS 2022, `arXiv:2204.06974`).

### 5. Specialist-Domain Scope and Evaluation Tasks

Currently **rhetorical and strained**. Narrow enterprise pipelines exist, but "tool-calling agents" ([main.tex](main.tex#L193)) ingest open-ended untrusted context and are *not* high-specificity; on real critical-path systems, deterministic sandboxing and output validation—not weight masks—must enforce safety. Scope becomes defensible only if narrow tasks saturate far below generic text without losing tail recall.

*Three strongest public task families* (plus WildChat/LMSYS-Chat control):
1. **Strict schema extraction:** Biomedical/financial NER-to-JSON (BC5CDR or BioRED)—tightest distribution, best-case saturation.
2. **Constrained executable parsing:** Text-to-SQL (BIRD/Spider) or single-domain BFCL—objective execution accuracy with concrete critical-path risk.
3. **Rare-positive triage:** Legal clause review (CUAD) or CVE/CWE classification (PrimeVul/BigVul)—tests critical-path tail recall directly.

### 6. Verdict

**Proceed with named changes.** Don't stop yet: measuring whether specialist tasks separate from generic text in MLP activation space is cheap on CPU and worth settling. Before G2–G4b ([README.md](README.md#L39-L50)): (1) fix Defs. 1–2 and Hyp. 4 (normalized $c_j$, monotone/churn-aware saturation); (2) run the attack-agnostic overlap pre-gate and stop if weak; (3) make staged multi-block masking primary; (4) stealth-constrain A2 with a reproducible inert-marker benchmark; (5) evaluate tail recall.

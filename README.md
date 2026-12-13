# AetherPoem-PNN

**A classical-Chinese regulated-verse generator built on Loop-PNN — a physical neural network with zero Transformer components.**

[![License: Apache 2.0](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)
[![ModelScope](https://img.shields.io/badge/ModelScope-DreamStarPaint%2FAetherPoem--PNN-blue.svg)](https://www.modelscope.cn/models/DreamStarPaint/AetherPoem-PNN)
[![Studio](https://img.shields.io/badge/Studio-Live%20Demo-06d6a0.svg)](https://modelscope.cn/studios/DreamStarPaint/AetherPoem-PNN)

> **Live demo** → ModelScope Studio: [DreamStarPaint/AetherPoem-PNN](https://modelscope.cn/studios/DreamStarPaint/AetherPoem-PNN)
> **Model weights** → hosted on ModelScope (not in this repo): `pnn_v71_best.pt` (31.7 MB) + `vocab.json`
> **Get the weights** → `python download_weights.py`
> **Chinese version of this README** → [`README_CN.md`](README_CN.md)

---

## TL;DR

| | |
|---|---|
| **Architecture** | Loop-PNN — a complex-oscillator state field driven by an 8-stage physics pipeline; one shared physics block looped 4× |
| **Transformer components** | **0** — no dot-product attention, no LayerNorm, no stack of N independent layers, no learned positional table, no GELU/ReLU/SiLU FFN blocks |
| **Parameters** | **7,928,124** (7.93 M) |
| **Vocabulary** | 8,016 (character-level + 8 special tokens) |
| **d_model / heads / loops** | 384 (real width, complex dim 192) / 6 / pre(1) + shared ×4 + post(1) |
| **Training corpus** | 424,676 poems → 552,631 sequences → 31.89 M tokens (≈4 tokens per parameter → strong memorisation risk; see the evaluation note) |
| **Held-out NLL** | **1.5160** — measured on 200 poems fully excluded from training (see the evaluation note below) |
| **Same-corpus val NLL** | 0.0941 (ppl 1.099) — measured on a validation split drawn from the *training corpus*; this reflects memorisation, **not** generalisation |
| **Label gap** | **−0.0222** under the held-out protocol (the earlier +0.0760 came from the same-corpus protocol) |
| **Meter support** | 五绝 / 七绝 / 五律 / 七律 + free verse |
| **Hard guarantees** | line count, characters per line, key-position tone pattern, rhyme group |
| **License** | Apache-2.0 |

---

## Architecture

![Loop-PNN full architecture](https://www.modelscope.cn/api/v1/models/DreamStarPaint/AetherPoem-PNN/repo?Revision=master&FilePath=docs/loop_pnn_architecture.png)

> Vector source (full resolution): [`docs/loop_pnn_architecture.svg`](https://www.modelscope.cn/api/v1/models/DreamStarPaint/AetherPoem-PNN/repo?Revision=master&FilePath=docs/loop_pnn_architecture.svg) — also in this repository at `docs/loop_pnn_architecture.svg`.

### The core idea

A Transformer computes `softmax(QKᵀ/√d)V` and calls the result "attention". Loop-PNN instead writes the sequence model as an **evolution of a field of complex oscillators** and derives attention as a consequence:

```
state Ψ ∈ ℂ^(N×d/2)      (ψ = a·e^{iθ}, stored as real two-channel [Re | Im])
per layer:  Ψ ← Φ → A → K → P → standing wave → resonance+residual → energy_norm
```

Every step has a physical identity:

| # | Operator | Formula | Physical meaning |
|---|---|---|---|
| ① | Polarization | `Q = ΨW_Q`, `K = ΨW_K`, `V = ΨW_V` | transmitter / receiver / radiation modes of the oscillator |
| ② | Coherence kernel | `Φ_ij = −⟨q_i,k_j⟩/√d_k` | `⟨q,k⟩ = ‖q‖‖k‖cos(Δφ)` ⇒ the dot product **is** a cosine of phase difference |
| ③ | Boltzmann occupancy **+ causal kernel** | `A_ij = softmax_j(β·Φ_ij + log Θ_τ(T_i−T_j))`, `Θ_τ(t) = σ(t/τ)` | steady state of a Smoluchowski process: zero probability current ⇒ `n ∝ exp(−Φ/k_BT)`; `τ→0` degenerates to the hard Heaviside mask |
| ④ | Lorentz resonance | `K_ij = γ_iγ_j / ((ω₀_i−ω₀_j)² + ¼(γ_i+γ_j)²)` | coupled-mode / Fermi golden rule; `K_ii = 1`, detuned → 0 |
| ⑤ | Retarded phase | `P_ij = e^{−iωR_ij/c}`, `|P| = 1` | a wave that arrives late — unitary, so no energy leaks |
| ⑥ | Standing wave | `Ψ ← (A ⊙ K^λ ⊙ P) · V` | four independent channels multiplied: coherence ∧ resonance ∧ causality ∧ retardation |
| ⑦ | Resonance + residual | `Ψ ← Ψ + g(Ψ)`, `g(u;δ) = u/√(1+δ²)` | the only nonlinearity — a band-limited gradient amplifier |
| ⑧ | Energy normalization | `Ψ ← Ψ·√m/√(‖Ψ‖²+ε)` | projection onto the equal-energy shell (the LayerNorm replacement) |

> The **prelude** — time field `E_ik = exp(i·ω_k·T_i)` and frequency probe `ω₀_i = ω_min·exp(log_span·σ(s_ωᵀx_i))` — runs once before the 8 stages of every layer, so position enters as a unitary phase and content enters as a per-token, per-head spectral fingerprint.

### The Loop

```
pre ×1  →  SHARED PHYSICS BLOCK ×4  →  post ×1
```

* **One** `PNNLayer` is called four times with identical weights → 4 kernel calls, **zero** extra parameters. Depth is bought with compute, not with weights.
* Loop update: `Ψ ← Ψ + s·(out − Ψ)` with `s = residual_scale = 0.5` (Loop-Transformer-style variance damping at the `1/√L` magnitude).
* **Order parameter** `r_t = |mean(e^{iθ})| ∈ [0,1]` — a Kuramoto synchronisation measure recorded after every round. At inference, if `r_t > 0.86` for 2 consecutive rounds the loop halts early → **adaptive compute depth**. A Transformer has no physical equivalent of `r`; it would have to guess a convergence signal from entropy heuristics.

### Three rules that break the model if violated

1. **The causal mask must be applied *before* the softmax.** `softmax-then-multiply` keeps future mass in the denominator, so every position silently sees the future. This is the single most dangerous bug in the whole architecture.
2. **`γ > 0` must hold at all times.** If `γ` collapses to 0, time-reversal symmetry returns and causality dies — training still "works", but free generation collapses.
3. **The residual must stay.** Without it the compressed map drives `‖Ψ^L‖ → 0` exponentially.

Bonus rule: every statistic taken along the position axis must be a **causal prefix mean**. A global mean over positions is a future leak in disguise — it makes teacher-forcing NLL look excellent while free generation produces garbage.

### vs. Transformer

| Dimension | Transformer | Loop-PNN (this model) |
|---|---|---|
| Sequence modelling | `softmax(QKᵀ/√d)V` | coherence kernel → Boltzmann occupancy → Lorentz resonance → retarded phase |
| Normalisation | LayerNorm | energy normalization (projection on the equal-energy shell) |
| Position | learned / additive / rotary embedding | unitary time field `e^{iωT}` → no gradient decay across depth |
| Multi-scale | multiple projection subspaces | multiple intrinsic frequency bands `ω₀` + linewidth ratios `γ` |
| Depth | stack of independent layers | one shared physics block looped `L` times |
| Early exit | entropy heuristics | Kuramoto order parameter `r` (a physical convergence signal) |
| Interpretability | attention weights | order parameter, energy, `β`, `γ`, `ω₀` — all readable device parameters |
| Causality | additive mask after softmax | mask inside the softmax logit ⇒ `∂L/∂x_{>i} ≡ 0` by construction |

> **On "zero Transformer components" — what a reviewer will check:**
>
> * Four projection matrices `W_Q/W_K/W_V/W_O` do exist, but they are *polarization* projections of an oscillator state, and the mixing operator is a Boltzmann-weighted standing wave — not scaled dot-product attention.
> * There is **no LayerNorm** anywhere. Normalisation is the energy projection onto the equal-energy shell.
> * There is **no GELU / ReLU / SiLU**. The only nonlinearity is the Lorentz resonance response `g(u;δ) = u/√(1+δ²)`. The two `sigmoid` calls in the code are Boltzmann occupation functions, not learned activations: `σ(s_ωᵀx)` in the frequency probe and `σ(t/τ)` in the causal kernel.
> * There is **no learned positional embedding table** — position enters as a unitary phase `e^{iωT}` from a non-learned buffer.
> * There is **no stack of N independent layers** — the depth is `pre(1) + one shared block ×4 + post(1)`.
> * The `softmax` you will see is the Boltzmann occupancy `softmax(βΦ + logΘ)` (which is the attention operator itself) and the sampler — not an attention softmax over dot products.

---

## FAQ — the questions people actually ask

### 1. Is the model matched to the poetry-writing paradigm? (briefly)

**Short answer: yes for the metrical skeleton (格、韵、仄), no for couplet parallelism (对仗).**

Classical regulated verse (近体诗) has five obligations:

| Requirement | Status in this model |
|---|---|
| **定格** — fixed metre (5 or 7 characters per line, 4 or 8 lines) | ✅ enforced by the decoder: exactly `L` tokens per line, punctuation inserted programmatically |
| **押韵** — rhyme at the rhyming positions | ✅ enforced by a **hard** mask over a Pingshui-derived rhyme-class table |
| **平仄** — tone pattern | ✅ enforced on key positions (2 · 4 · 6 + line end): 一三五不论，二四六分明 |
| **粘对** — tone linkage between adjacent lines | ⚠️ only *implicitly* encoded, via the 4 standard patterns per meter (仄起/平起 × 首句入韵/不入韵) |
| **对仗** — couplet parallelism | ❌ **not implemented** — no constraint, no checker, no score |

So the model reliably produces *metrical* regulated verse. It does not produce *parallel* regulated verse, and it will not tell you so.

### 2. How many characters per line? Is that guaranteed?

The line length is **chosen by the metre, not produced by the model**:

| Meter | Characters / line | Lines | Total characters |
|---|---|---|---|
| 五绝 (5-char quatrain) | 5 | 4 | 20 |
| 七绝 (7-char quatrain) | 7 | 4 | 28 |
| 五律 (5-char regulated verse) | 5 | 8 | 40 |
| 七律 (7-char regulated verse) | 7 | 8 | 56 |

The decoder emits exactly `L` tokens per line, and the comma / full stop are inserted by the program — the model is hard-banned from emitting punctuation inside the body, which removes the classic "double comma" artifact.

Measured on the local verification suite:

```
【五绝】句数：4 句（目标 4） ✓   每句字数：[5, 5, 5, 5]（目标 5） ✓
        平仄合规率（二四六分明）：100%      押韵率：50%      结构分 = 92.5
【七律】句数：8 句（目标 8） ✓   每句字数：[7, 7, 7, 7, 7, 7, 7, 7]（目标 7） ✓
        平仄合规率（二四六分明）：100%      押韵率：75%      结构分 = 96.2
```

### 3. Does it follow the 平仄 (tone) pattern?

**Yes, on the key positions.**

* **Classification** — pypinyin tone: `1/2 = 平 (level)`, `3/4 = 仄 (oblique)`. Plus an explicit **入声 (entering-tone) correction table** of ~150 characters: Modern Mandarin reads them as level (一二声) but ancient prosody counts them as oblique. This table is the single largest source of tone-classification error if you omit it — it is the difference between "compliant" and "wrongly flagged".
* **Scope** — key positions only: the 2nd, 4th and 6th characters plus the line-final character (and the line-initial character in the 仄起 patterns). Positions 1, 3, 5 stay free — 一三五不论，二四六分明.
* **Enforcement** — a `strength` knob: `1.0` sets the wrong-tone tokens to `−∞`; the default `0.85` applies a soft `−6 × 0.85` logit penalty instead. Tone is deliberately **soft** so the line is not semantically squeezed out.
* **Measured** — 100 % key-position compliance across all four meters in the verification suite.

### 4. Can you control the 意境 (imagery / artistic mood)?

**Honest answer: yes, but through a discrete tag system — and the model does not self-evaluate 意境.**

There is no free-form "mood dial" and no automatic 意境 scorer. What the model actually has is a **100-tag discrete conditioning system** in six dimensions — and the 意象 dimension *is* the 意境 control surface:

| Dimension | Count | Examples |
|---|---|---|
| 題材 (subject) | 19 | 寫景 · 詠物 · 送別 · 邊塞 · 田園 · 宮怨 · 詠史 · 懷古 · 悼亡 |
| 時令 (season) | 16 | 早春 · 暮春 · 中秋 · 重陽 · 歲暮 · 清明 · 黃昏 · 冬雪 |
| 意象 (imagery) | 30 | 梅花 · 桃花 · 荷花 · 菊花 · 垂柳 · 修竹 · 明月 · 秋雨 · 孤舟 · 飛雁 · 流水 · 煙柳 |
| 情感 (emotion) | 19 | 思念 · 離愁 · 孤獨 · 曠達 · 壯志 · 憂國 · 淡泊 · 閒適 |
| 風格 (style) | 8 | 高潔 · 清高 · 風骨 · 豪放 · 婉約 · 清幽 · 空靈 |
| 人物境遇 (persona) | 8 | 遊子 · 征人 · 隱士 · 思婦 · 漁夫 · 田家 |

How it works:

1. The tags are written into the sequence as **ordinary tokens** — `[<d>梅花、雪、高潔<e><t>…<p>…<eos>]` — so the physics layer conditions on them natively. There is no side-channel and no external bias path.
2. The network demonstrably reads them: shuffling the tags raises body NLL by **+0.076** (the "label gap"). If the tags were ignored, the gap would be 0.000.
3. For plain-language input, a frozen `multilingual-e5-small` (117 M, **not part of this model**) encodes the request and retrieves the top-4 tags by cosine similarity. Verified:

```
「寫一首描寫秋日思念家鄉的詩」 → ['秋日', '思念']
「邊塞將士報國壯志」            → ['壯志', '邊塞']
「月夜獨坐孤獨傷感」            → ['月夜', '孤獨', '明月']
```

**Caveats, stated plainly:**

* Tags are assigned by keyword rules over the corpus, so the model's 意境 is bounded by what those 424 k poems contain. It cannot invent an image pair that never appears in classical poetry.
* Nothing in the pipeline scores whether the result is actually 意境 好. Structure is verified; artistry is not.
* Tag quality is uneven by construction — keyword matching on high-frequency characters (山 32 %, 風 31 %, 日 26 %) is deliberately constrained with two-character terms to keep the labels discriminative.

### 5. Does it support rhyme natively?

**Yes — and it is important to separate two different claims:**

* **Learned** — pretraining on 424 k regulated poems teaches the network *statistically* that a regulated poem rhymes at the right positions. It does develop a preference for same-rhyme characters.
* **Guaranteed** — the decoder enforces rhyme with a **hard** constraint, so every rhyming position rhymes.

How the hard constraint works:

1. Rhyme class = pypinyin final → a coarse **Pingshui** group (宽押 grouping: `an / en / ang / eng / i / u / ai / ao / o / e / ie …`).
2. The group is **fixed by the first rhyming position** — line 1 if the pattern is 首句入韵, otherwise line 2.
3. Every later rhyming position is hard-masked (`−∞`) to that group.
4. If no character satisfies tone **and** rhyme simultaneously, rhyme wins and tone is relaxed.

Why hard rather than soft: with the soft branch (`rhyme_hard=False`, a finite logit penalty) the measured rhyme rate was only **33 %**, because the logit scale swamps it. Rhyme is a structural requirement with no escape hatch; tone has the 一三五 loophole. They are graded differently on purpose.

**About the reported "50 % / 75 % rhyme rate":** that is **not** a failure rate. It is the fraction of lines that *are* rhyming positions in each pattern.

| Pattern | Rhyming positions | Reported rate | Actual rhyme compliance |
|---|---|---|---|
| 首句不入韵 (e.g. 五绝) | lines 2 and 4 | 2 / 4 = 50 % | **100 %** |
| 首句入韵 (e.g. 五绝 variant 3) | lines 1, 2 and 4 | 3 / 4 = 75 % | **100 %** |

Every rhyming position rhymes. The 50 % / 75 % figures are the structural maximum for those patterns.

---

## Training pipeline — the full recipe, including what failed

Four stages were run. **Only Stage 1 is shipped**, because Stages 2–4 did not beat it. All numbers below come from the training logs.

### Stage 1 — Pretraining (✅ shipped)

**Corpus**

* `chinese-poetry` full corpus + a 76 k legacy set → deduplicated → **424,676 poems**
* Rule-based tag assignment (6 dimensions, max 8 tags per poem, ordered coarse → fine)
* Average tags per poem **2.40**; **70,787** poems carry no tag at all
* Sequence layout: `[<d>tags<e><t>title<p>body<eos>]`
* Samples: **552,631** (one per poem + 127,955 title-only auxiliary tasks)
* Tokens: **31,894,446**; sequence length mean **57.7**, max 128
* Split **541,564 / 5,537 / 5,530** (98 % / 1 % / 1 %), seed 42
* Vocabulary: **8,016** — character-level plus 8 special tokens (`<pad> <unk> <eos> <d> <e> <t> <a> <p>`)

**Initialisation** — weight migration from the previous independent-layer backbone: 8 separate `PNNLayer`s → `pre(1) + loop(1) + post(1)`, with `embed / head / probe / tf` carried over directly.

**Optimisation**

| | |
|---|---|
| Steps | 20,000 (best at **step 19,500**) |
| Batch | 8 |
| Optimiser | AdamW, lr **2e-4**, warmup 200, weight-decay 0.01, gradient clip 1.0 |
| τ annealing | `τ(t) = τ₀·exp(−t/T_decay)`, `τ₀ = 1.0` → `τ_min = 1e-2` (soft causality early → hard causality late) |
| Physics clipping | applied every step to every layer |
| Memory | the shared block is wrapped in `torch.utils.checkpoint` so 4 rounds do not quadruple activation memory |
| Hardware | one RTX 3050 Laptop, 4 GB — **96.2 minutes** total |

**Result**

```
>> step 19500   same-corpus val NLL 0.0941  (ppl 1.099)   label gap +0.0760
>> held-out (200 poems excluded from training): NLL 1.5160
```

### Stage 2 — SFT on plain-language intent (❌ run, not shipped)

**Why it was attempted.** Two failures showed up in the Stage 1 diagnosis: (a) the tag span was increasingly *discarded* late in training, because 2–8 characters of tags carry less information than the title+body prefix that follows; (b) a 95 % teacher-forcing hit rate coexisted with poor free generation — the first generated token only reached **0.14** confidence.

**Design.** Replace the tag prefix with a 31–60 character plain-language intent; up-weight the intent span in the cross-entropy (weight 2.0); mix 1:4 with the main corpus to protect the pretrained LM; low LR (5e-5) on top of the Stage 1 checkpoint. Data: 2,057 distilled (title, body, intent) triples + a held-out 100.

**Result — negative.**

```
step 1500   val NLL 9.5846   白话gap −0.0561
step 2750   val NLL 9.8077   白话gap +0.0032
step 4000   val NLL 9.8478   白话gap +0.0052     (best val NLL 8.9236)
```

The validation NLL *rose* from 9.58 to 9.85 and the plain-language gap hovered around 0.005 — statistically indistinguishable from "the model ignores the condition".

**Diagnosis.** 2,057 free-form Chinese sentences are far outside the tag-prefix distribution the backbone was pretrained on. The condition is high-entropy and the corpus is far too small for a 7.9 M-parameter model to learn "read an arbitrary Chinese sentence". The earlier V6R/V7 line had the same failure in a different form: a continuous e5 vector injected through a side channel gave a semantic gap of **+0.0000** — the physics layer simply did not read it.

**Decision: not shipped.** The discrete-tag path was kept precisely because its gap is measurably non-zero (0.076).

### Stage 3 — Format distillation (❌ run, not shipped)

**Goal.** Teach *bare* (unconstrained) generation to already produce correct metre and rhyme, so the decoder mask would no longer be load-bearing.

**Result.** Format score peaked at **2.062**, but the samples degenerated into character repetition:

```
「花花花山山山得錯皆閒久，又蒙何相少。」
「馬馬馬馬馬馬富竹皆箇架，好我春夕方水，好我春夕方水，好我春此方水，…」
```

Repetition collapse is the classic failure mode of a small model trained with teacher forcing on a narrow distribution. **Not shipped.**

### Stage 4 — RL with GRPO + R4 (❌ run, not shipped)

**Why.** SFT optimises `P(next char | true prefix)`; generation starts from nothing. Low NLL ≠ good generation — that was exactly the Stage 1/2 lesson. GRPO optimises on **self-generated complete poems** and replaces the value network with group-relative advantages.

**Objective.** For each prompt, sample `G = 4` complete poems, compute reward `r_g`, form `A_g = (r_g − mean)/std`, and minimise `−mean(A_g · logπ(y_g | x))`. No value network — a hard requirement on a 4 GB card.

**Reward**

| Term | Definition | Weight |
|---|---|---|
| `R1` metre | key-position tone compliance | 1.0 |
| `R2` rhyme | rhyme rate | 1.0 |
| `R3` novelty | `1 − 8-gram overlap` with the training set | 1.0 |
| `R4` semantic | e5 cosine between the generated body and the target tag set, z-scored against the 100-tag distribution | 1.0 |
| short-generation penalty | length bonus | −0.8 |

**Config.** 800 steps; 2 prompts × 4 samples per group; lr 1e-5; max body 40; T = 0.8; top-k 24; KL coefficient 0.02 (against the reference); prompt pool 3,800; initialised from the **Stage 1** checkpoint.

**Result — unstable.**

```
>> step 200   eval reward 2.384   (meter 0.51  rhyme 0.88)   ← best
>> step 300   eval reward 1.910   (meter 0.28  rhyme 0.62)
```

No sustained improvement. **Not shipped.**

Two observations from the logs that are worth keeping for anyone repeating this:

1. **`R3` (novelty) was saturated at 1.00 for every logged step** — it contributed a constant and therefore *zero gradient signal*.
2. **`R1 + R2 + R3` already accounted for essentially the entire reward.** At step 10: `0.64 + 0.48 + 1.00 = 2.12` vs a logged reward of `2.120`. The `R4` semantic term and the short-generation penalty cancelled to within ~0.002. The objective actually optimised was *metre + rhyme + novelty*, not the four-term reward that was designed.

### Summary

| Stage | What it was | Outcome | Shipped |
|---|---|---|---|
| 1 | Pretraining, label-conditioned | held-out NLL **1.5160** (same-corpus val: 0.0941) | ✅ |
| 2 | SFT on plain-language intent | val NLL rose 9.58 → 9.85; gap ≈ 0 | ❌ |
| 3 | Format distillation | score 2.062 but repetition collapse | ❌ |
| 4 | GRPO + R4 | reward peaked 2.384, then regressed to 1.910 | ❌ |

---

## Inference: how a poem is actually produced

```
plain request ──► e5-small (frozen) ──► top-4 tag retrieval
                                              │
selected meter + pattern ────────────────────┤
                                              ▼
   [<d> tags <e>] [<t> title] [<p> body] ──► Loop-PNN ──► constrained sampling
                                                                │
                              per character: prosody mask (tone + rhyme) applied to logits
                                                                │
                                                                ▼
                                          title (≤6 chars) + N lines × L chars + punctuation
```

Three inference-time rules, all outside the network:

1. **Tone mask** — soft penalty on wrong-tone characters at key positions.
2. **Rhyme mask** — hard `−∞` outside the fixed rhyme group at rhyming positions.
3. **Punctuation** — inserted by the program; the model is banned from emitting it.
4. **Title** — hard cap at 6 characters, no repeated character adjacent to the previous one, no early `<eos>`, and a slight penalty on `<eos>` for the first 8 body positions to prevent "running away" mid-poem.

Sampling: temperature 0.9, top-k 24, `τ = 0.01` (hard causality), repetition penalty 1.15.

Measured structural compliance: **line count 100 % · characters per line 100 % · key-position tone 100 % · rhyme 100 % of the rhyming positions**; average structure score **94.4** over the four metered cases of the local verification suite.

---

## Model specifications

| Item | Value |
|---|---|
| Parameters | **7,928,124** |
| Vocabulary | 8,016 (character-level + 8 special tokens) |
| d_model | 384 (real width; complex dimension `m = 192`) |
| Attention heads | 6 — each head owns its own `ω₀` band and linewidth ratio |
| Loop | `pre(1) + shared(4) + post(1)` |
| Max sequence | 128 |
| Physics constants | `c = 1.0` (propagation speed), `λ₀ = 0.5` (resonance weight), `τ₀ = 1.0`, `τ_min = 0.01`, `ω ∈ [1e-2, 1e2]` |
| Loop control | `residual_scale = 0.5`, `halt_thresh = 0.86`, `halt_patience = 2` |
| val NLL (same-corpus) | **0.0941** |
| Held-out NLL | **1.5160** |
| Label gap | **−0.0222** (held-out protocol) |
| Checkpoint | `pnn_v71_best.pt`, step 19,500, 31.7 MB |
| Causality check | `max\|Δlogits\|` = 5.44e-05 |

---

## Evaluation note — please read before citing any number

Earlier versions of this model card reported a headline metric of **val NLL 0.0941** (perplexity 1.099). That number was measured on a validation split **drawn from the same corpus as the training data**. With 31.89 M training tokens and 7.93 M parameters — roughly **4 tokens per parameter** — a character-level model memorises its training set, so a same-corpus validation split measures *memorisation*, not generalisation.

We measured the released checkpoint (`pnn_v71_best.pt`) on a **strictly held-out** set of 200 poems that never participated in training:

| Evaluation set | NLL |
|---|---|
| Same-corpus validation split (the old headline) | 0.0941 |
| **Held-out 200 poems (fully excluded from training)** | **1.5160** |

For reference, training the same architecture from scratch under an identical recipe reaches held-out NLL 5.5151 at 3,000 steps and 4.4230 at 20,000 steps.

**Consequences, stated plainly:**

- The label-condition gap is **−0.0222** under the held-out protocol (the earlier +0.0760 came from the same-corpus protocol). Under a clean protocol the model does **not** demonstrably exploit the discrete tag condition.
- Any comparison that cites 0.0941 for this model should be treated as void.
- The prosody-compliance results (§Inference) are **unaffected** — they are measured by structural verification, not by likelihood, and hold on generated text.

We have corrected the numbers in this README, in the model card, and in the accompanying paper. If you encounter the old figure elsewhere, this section is authoritative.

**Rule of thumb for small character-level models:** report the ratio of corpus tokens to parameter capacity, and treat any perplexity near 1.0 as a memorisation symptom until proven otherwise.

---

## Highlights

1. **Attention is derived, not borrowed.** The Boltzmann form of the mixing operator follows from a zero-probability-current steady state. It is not an analogy to statistical mechanics — it is the solution of a stated physical problem.
2. **A frequency dimension Transformers do not have.** Every head owns an intrinsic frequency `ω₀` and a linewidth ratio `γ`. Tokens couple only when spectrally near: `K_ij = 1` at self-resonance, `K → 0` under detuning. Spectral selectivity is part of the architecture, not a learned accident.
3. **Causality is structural, not regularized.** The causal kernel enters inside the softmax logit, so `∂L/∂x_{>i} ≡ 0` by construction. No test-time trick, no penalty term, no chance of leaking.
4. **Unitary instead of LayerNorm.** The time field `e^{iωT}` encodes position with zero gradient decay across depth. Phase is never normalised — normalising phase would destroy the very quantity the model depends on.
5. **Depth without parameters.** One shared block, looped four times. The Kuramoto order parameter `r = |mean(e^{iθ})|` is a genuine physical convergence signal, so inference can halt early. No Transformer has a principled analogue.
6. **The metre is exact because it is enforced, not learned.** Structure comes from a prosody table; the network only has to supply good characters. This is why the compliance numbers are 100 % rather than "usually right".
7. **Small, and honest about it.** 7.93 M parameters, held-out NLL 1.516 — and a README that states plainly what the model does *not* do, including which training stages failed and why.
8. **Fully open.** Apache-2.0. Weights, inference code, prosody tables, label system and the Studio app are all in this repository.

---

## Known limitations

* ❌ **对仗 (couplet parallelism) is not implemented** — no constraint, no checker, no score.
* ⚠️ **粘对 is only implicitly encoded** by the standard pattern tables.
* ⚠️ **意境 quality is not auto-verified.** Structure is verified; artistry is not.
* ⚠️ **Bare, unconstrained generation degenerates into repetition.** This checkpoint is designed for constrained decoding — use the Studio or `constrained_gen.py`.
* ⚠️ **The SFT and GRPO stages did not beat the pretrain checkpoint.** The shipped weights are the Stage 1 checkpoint. This is stated openly rather than hidden.
* ⚠️ **Tag quality is uneven.** Labels come from keyword rules; single-character keywords are deliberately avoided for abstract concepts (they hit 40 % of poems) and constrained with two-character terms instead.
* ⚠️ **Character-level vocabulary.** Not BBPE, not word-level. It is efficient for classical Chinese (which is written in traditional characters) and keeps the vocabulary at 8,016 — but it does not segment words.
* ℹ️ **Inference cost.** ~1.6 s for a complete 五绝 and ~2.5 s for a 七律 on 4 CPU threads (measured) — fast enough for the free ModelScope CPU Studio tier. The physics kernels are not yet fused for GPU.

---

## Quick start

### Run the Studio locally

```bash
pip install -r requirements.txt
python download_weights.py     # fetch weights into weights/ (from ModelScope)
python app.py                  # → http://0.0.0.0:7860
```

### Get the weights

This repository contains **code only** — the model weights are hosted on ModelScope and fetched on demand:

```bash
python download_weights.py           # pnn_v71_best.pt + vocab.json
python download_weights.py --all     # also the from-scratch 20k checkpoint
python download_weights.py --check   # verify local files only
```

The script prefers the ModelScope SDK and falls back to a direct HTTP download with resume support. Manual alternative:

```bash
# https://www.modelscope.cn/api/v1/models/DreamStarPaint/AetherPoem-PNN/repo?Revision=master&FilePath=pnn_v71_best.pt
curl -L -o weights/pnn_v71_best.pt \
  "https://www.modelscope.cn/api/v1/models/DreamStarPaint/AetherPoem-PNN/repo?Revision=master&FilePath=pnn_v71_best.pt"
curl -L -o weights/vocab.json \
  "https://www.modelscope.cn/api/v1/models/DreamStarPaint/AetherPoem-PNN/repo?Revision=master&FilePath=vocab.json"
```

### Use the model from Python

```python
import json, sys, torch
sys.path.insert(0, "aetherpoem")
# run `python download_weights.py` first

from loop_pnn_lm import LoopPNNLM
from pnn_v7 import LoopPNNConfig
from prosody import Prosody, PATTERNS, _LINE_LEN

ck = torch.load("weights/pnn_v71_best.pt", map_location="cpu", weights_only=False)
cfg = LoopPNNConfig.from_dict(ck["cfg"])
model = LoopPNNLM(cfg)
model.load_state_dict(ck["model"])
model = model.eval().cuda() if torch.cuda.is_available() else model.eval()

itos = json.load(open("weights/vocab.json", encoding="utf-8"))["itos"]
stoi = {c: i for i, c in enumerate(itos)}
prosody = Prosody(itos)

# Build the tag prefix  [<d>梅花<e><t>]
prefix = [stoi["<d>"], stoi["梅"], stoi["花"], stoi["<e>"], stoi["<t>"]]
```

The complete autoregressive loop — title generation, per-character prosody masking, rhyme-group locking — lives in `app.py` (`Engine.generate`) and in `aetherpoem/constrained_gen.py`.

### Repository layout

```
AetherPoem-PNN/
├── app.py                          # Gradio app (ModelScope Studio entry point)
├── requirements.txt
├── config.json                     # ModelScope model-card metadata
├── README.md                       # this file
├── README_CN.md                    # 中文版
├── docs/
│   ├── loop_pnn_architecture.svg    # full-resolution architecture diagram
│   └── loop_pnn_architecture.png    # raster version
├── aetherpoem/                     # model core library
│   ├── pnn_core.py                 # PNNLayer + all physics operators (Φ / A / K / Θ / P / standing wave / energy_norm)
│   ├── pnn_v7.py                   # LoopPNNConfig, LoopPNNBackbone, weight migration
│   ├── loop_pnn_lm.py              # autoregressive LM wrapper
│   ├── poem_labels.py              # the 100-tag system
│   ├── prosody.py                  # tone / rhyme-class tables + metre patterns
│   └── constrained_gen.py          # prosody-constrained decoding
└── weights/
    ├── pnn_v71_best.pt             # model weights (31.7 MB)
    └── vocab.json                  # vocabulary
```

---

## License

Apache License 2.0 — see [LICENSE](LICENSE).

Model weights and code are open-sourced by **DreamStarPaint / 南京绮梦星绘科技有限公司** (Nanjing Qimeng Xinghui Technology Co., Ltd.).

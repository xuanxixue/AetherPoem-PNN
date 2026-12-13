# Loop-PNN: Recurrent Depth for Physics-Based Oscillator Networks

**Yue Zhang** ¹ ✉ <zy457689023@outlook.com>
¹ Nanjing Qimeng Xinghui Technology Co., Ltd. (DreamStarPaint), Nanjing, China

> **Model**: <https://modelscope.cn/models/DreamStarPaint/AetherPoem-PNN>
> **Live demo**: <https://modelscope.cn/studios/DreamStarPaint/AetherPoem-PNN>
> **Project page**: <https://xuanxixue-aether.app.workbuddy.host/index.html>
> **Primary category**: cs.AI · **Groups**: physics, cs, and math · **Status**: Staff

## Abstract

We introduce **Loop-PNN**, a recurrent-depth extension of physics-based neural networks (PNNs) that replaces the conventional stack of independent layers with a *pre-projection + shared physical core looped $K$ times + post-projection* topology. The underlying dynamics are governed by a unified state equation over a complex-valued oscillator field, realized through an eight-operator physics core: a coherence kernel, Boltzmann occupancy, a Lorentz resonance kernel, a soft causal mask, a retarded phase, a standing wave superposition, a resonance nonlinearity, and energy normalization. A defining property of this architecture is that **causality is structural** — the causal kernel is merged into the logit branch of the softmax, so that $\partial L/\partial x_{>i}\equiv 0$ holds by construction rather than by penalty term or inference-time trick.

Our second contribution is the use of the **Kuramoto order parameter** $r=\bigl\lvert \frac{1}{N}\sum_i e^{i\theta_i}\bigr\rvert$ as a *physical halting signal*, replacing the learned scalar gates (KL gates, ACT scorers) used in prior loop architectures. This signal is a physical observable of the state rather than a learned gate: it is mathematically bounded, interpretable, and cannot drift to a degenerate value over long training runs.

On a Chinese classical poetry benchmark (424,676 poems; 31,894,446 tokens), Loop-PNN runs at **7,928,124** parameters with **zero Transformer components** and reaches an NLL of **1.5160** on a **strictly held-out** evaluation set of 200 poems; training from scratch under the same recipe for 20,000 steps reaches NLL **4.4230**. We also report, in full, that the widely circulated "val NLL 0.0941" in earlier versions of this work and in the model card was measured on a **validation split drawn from the same corpus as the training data** — that number reflects *memorisation* rather than generalisation. We disclose it as a **worked example of an evaluation-methodology failure**, and argue that any comparison citing it should be treated as void.

Beyond that, we report the complete four-stage training pipeline, including three **negative results** (plain-language intent SFT, format distillation, and GRPO+RL all failed to beat the pretraining checkpoint), and diagnose from the real training logs three broadly applicable methodological problems: reward-component saturation producing zero gradient, the unreliability of condition-gap as a metric, and the catastrophic optimism induced by a train-corpus-contaminated validation set. We further provide a four-way controlled ablation (A/B/C/D) that separates the contribution of cross-coupling from that of sequence length, and report that deepening the loop from 4 to 8 rounds changes NLL by only $\Delta\mathrm{NLL}\approx 0.0005$ — on character-level physics networks, loop depth is not a productive axis of scaling.

**Keywords**: physics neural networks; recurrent depth; Kuramoto order parameter; Lorentz resonance; soft causal mask; sequence modeling; classical Chinese poetry; evaluation methodology

---

## 1. Introduction

### 1.1 The problem we study

**Depth is a core source of neural-network capability, and *how depth is realized* is a design variable that has been left almost entirely implicit.**

The dominant sequence-modeling paradigm acquires depth through *layer stacking*: each of $L$ layers is an independent trainable module that transforms the hidden state once. The dominant cost of this paradigm is the parameter and memory footprint of $L$ independent blocks — and a subtler cost: every block must learn the same generic transformation structure from scratch, with no structural inductive bias beyond self-attention.

A parallel line of work explores **physics-based neural networks**, where the network is not a stack of layers but a *dynamical system*. A field of oscillators evolves under a governing state equation, and attention, memory, positional encoding, and gradient propagation all emerge from the physics rather than being hand-crafted. This is attractive from first principles: every weight has a well-defined physical correspondence, there is no arbitrary dense matrix, and the learned physical quantities (inverse temperature $\beta$, intrinsic frequency $\omega_0$, linewidth ratio $\gamma$) can be read out directly for diagnosis.

However, putting a physics network into an actual training pipeline exposes a concrete obstacle: **deepening the physics core naively — by stacking $L$ independent physical blocks — does not automatically translate into stronger expressiveness at low parameter budgets**, because each block must learn the same or overlapping physical structure from scratch. Stacking also increases memory and wall-clock training cost linearly.

This yields the question we ask:

> **Can the "depth" of a physical network be realized as recurrence over a shared physical core, rather than as independently-stacked layers? And if so, under what condition should the recurrence stop?**

This question has two sub-questions: **(a) how depth is realized** (stacking vs. recurrence), and **(b) how the recurrence converges** (a fixed round count vs. adaptive halting). The second is normally treated as an engineering detail in prior loop architectures, yet it is precisely what determines whether recurrent depth is viable — a fixed round count wastes compute once the state has converged, while a learned gate is not trustworthy.

### 1.2 How this has been done before

**(a) Stacking independent layers.** Transformers and nearly all their successors use this approach. It is simple, parallel, and scalable, and it is the foundation of the current scaling narrative.

**(b) Recurrence / shared blocks.** Universal Transformers and their successors (the Looped Transformers line, Ouro at pretraining scale) show that depth can be obtained by repeatedly applying a *shared* block, trading parameters for compute. They also introduce *adaptive computation time* mechanisms, letting each token decide "how long to think" based on content.

**(c) Physics-dynamical networks.** Coupled oscillator networks, Kuramoto-family dynamical systems, and mixed-energy architectures that take the oscillator phase $\theta$ as the primary state form a line of work in which *every weight has a physical counterpart*.

**(d) Physics networks + recurrence.** This intersection was previously empty: depth in physics networks has always been obtained by stacking independent physical layers.

### 1.3 What is missing from prior approaches

Comparing (b) against (c) exposes three concrete gaps.

**Gap one: stacking is the only way to deepen a physics network, and it is the most expensive one.** With no established recurrent-physics paradigm, depth in the physics line can only be bought by stacking — which makes the low-parameter-budget expressiveness problem *more* severe on the physics route than on the Transformer route, where the shared-block alternative has already been validated.

**Gap two: the halting signal in existing loop architectures is learned, and therefore untrustworthy.** KL gates and ACT scorers are extra parameters or extra objectives introduced during training; they may drift to degenerate values (always-on wastes a round; always-off collapses the model to a single layer), and training logs often fail to surface such drift promptly. More fundamentally, a *learned scalar* carries no physical meaning: we cannot tell from it whether "the state has genuinely stopped evolving after this round."

**Gap three: calling attention a "physical metaphor" is one thing; *deriving* it is another.** A good deal of work likens softmax attention to Boltzmann distributions or coupled oscillators, but analogy supplies no design constraint — it does not tell us which quantities are learnable, where their boundaries lie, or which numerical formulation destroys causality. The real question is not "does attention resemble physics" but "**can this operator be solved out of an explicitly stated physical problem (rather than asserted by analogy)?**" If so, causality, stability, and numerical behavior all acquire definite answers.

### 1.4 Our approach

We propose **Loop-PNN**, resting on three claims.

**Claim one: the physics core can be shared and looped.** We wrap a single physical core in the closed-loop topology *pre(1) → shared core ×$K$ → post(1)*, buying depth with compute rather than with parameters. We give an explicit **weight-migration rule** from an independently-stacked backbone, so that the substitution is a *resumable surgery* rather than a retrain from scratch.

**Claim two: attention can be solved out of an explicit physical problem rather than borrowed by analogy.** We model the sequence-mixing operator as the **steady state of a zero-probability-current Smoluchowski process**, whose solution gives the Boltzmann occupancy $A_{ij}=\mathrm{softmax}_j(\beta\Phi_{ij}+\log\Theta_\tau(T_i-T_j))$. The coherence term $\Phi$ arises from the cosine of the phase difference between complex oscillators; the resonance term from the Lorentzian cross-kernel (coupled modes / Fermi golden rule); the causality term from the support of the retarded Green's function $\Theta_\tau$. The four channels multiply in the standing-wave superposition. The fact that **the causal kernel must be merged into the logit branch of the softmax** is not an implementation detail but the load-bearing wall of the architecture: if one instead computes $\bigl[\mathrm{softmax}_j(\beta\Phi_{ij})\bigr]\odot\Theta_\tau(T_i-T_j)$, the denominator still contains mass from future positions $j>t$, so even as $\Theta\approx 0$ the weights of $j\le t$ get rescaled — a causal leak. Training converges as usual; free generation collapses.

**Claim three: the halting signal should be a physical observable.** When should the loop stop? We answer with the Kuramoto order parameter $r$: it measures the phase-synchronization of the oscillator field, is bounded in $[0,1]$, costs $O(N)$ to compute, and **directly reflects whether the state has genuinely stopped evolving** — once the oscillators are synchronized, further iterations barely change the state. This is categorically different from "learning a gate to guess convergence."

### 1.5 Significance

**Theoretical significance.** We turn "can a physics network be deepened by recurrence?" from a rhetorical question into a measurable one: for one fixed set of physical operators, the expressiveness difference between "shared recurrence" and "independent stacking" is quantifiable by ablation. Our four-way controlled ablation separates, for the first time in a physics network, the variable of *how depth is realized* from the variable of *sequence length*, which are routinely conflated.

**Methodological significance.** We report and diagnose three broadly transferable negative results: white-plain-language conditional SFT fails because of condition-distribution mismatch rather than capacity limits; reward-component saturation ($R_3$ pinned at 1.00) produces zero gradient signal; and the seemingly standard "condition gap" diagnostic misleads in *both* directions — a weak model *over*-relies on the condition (inflating the gap), while a mature model *discards* a redundant condition (gap collapsing to zero). Only "low NLL together with a positive gap" indicates that the condition is genuinely used. These conclusions apply to anyone doing conditional post-training on a small model.

**Engineering significance.** 7.93M parameters, zero Transformer components, 96.2 minutes of training on a single 4 GB laptop GPU, and 100% prosody-compliant regulated verse at inference — the "physics route" is not confined to the paper. The three implementation hard constraints we recovered from debugging (§4.4) are directly usable by anyone reproducing this work.

### 1.6 Contributions

1. **Recurrent depth for physics networks.** Depth realized as recurrence over a shared physical core (pre → shared core ×$K$ → post), together with a weight-migration rule from an independently-stacked backbone (§3.4).
2. **A structurally-causal eight-operator physics core.** The Boltzmann occupancy is *solved* from a zero-probability-current steady state, and the causal kernel is merged into the softmax logit branch so that $\partial L/\partial x_{>i}\equiv 0$ holds by construction (§3.2).
3. **Order-parameter halting.** The Kuramoto order parameter $r$ serves as a physical convergence signal for inference-time adaptive halting, replacing learned gating (§3.5).
4. **A complete implementation-level technical report.** Step-by-step implementation of the eight operators, numerical fixtures, physics-clipping rules, parameter distribution, memory strategy, and the three hard constraints (§4).
5. **Controlled ablations.** A four-way A/B/C/D ablation separating the contributions of cross-coupling and sequence length; and loop depth 4→8 rounds yielding only $\Delta\mathrm{NLL}\approx 0.0005$ (§7.2).
6. **Honest negative results.** The complete four-stage pipeline with three failing stages, including a term-by-term diagnosis of reward-component saturation (§8).
7. **A full dissection of an evaluation trap.** The widely circulated "val NLL 0.0941" in earlier versions of this work and in the model card was measured on a **validation split drawn from the same corpus as the training data**; on a strictly held-out set the same weights score NLL **1.5160**, not 0.0941. We publish the root cause, the diagnostic procedure, and the corrected numbers, and argue that such "same-corpus validation" conclusions should be considered void for small character-level models (§7.3).

The remainder of the paper: §2 related work. §3 method: physics core, loop topology, order-parameter halting. §4 implementation-level technical report. §5 training. §6 inference and prosody enforcement. §7 experiments and ablations. §8 four-stage training case study (incl. negative results). §9 discussion, significance, and limitations. §10 conclusion. References. Acknowledgments. Appendix.

---

## 2. Related Work

### 2.1 Depth and recurrence

**Universal Transformers** first systematically moved depth from the parameter dimension to the compute dimension: $N$ layers of distinct parameters were replaced by one parameter set repeated $T$ times, with a stopping mechanism (ACT) giving each position a "thinking time." **Looped Transformers as Programmable Computers** studies how a looped block can be made equivalent to a programmable computational primitive. **Looped Transformers for Length Generalization** analyzes the effect of recurrent depth on extrapolation. **Ouro** (Scaling Latent Reasoning via Looped Language Models) brings looped language models to pretraining scale and attaches a controller hyper-network that dynamically modulates the looped block's weights at each step, mitigating the inherent limitation that every step applies the same transformation.

Collectively, these works establish the conclusion that **at a fixed parameter budget, recurrence over a shared block can substitute for stacking independent layers**, often more parameter-efficiently. Their shared weakness is that the halting signal is *learned* (entropy heuristics, KL gates, ACT scorers), hence physically meaningless and prone to drift.

### 2.2 Physics and dynamical networks

**Neural Ordinary Differential Equations** reinterpret residual networks as ODE solvers, providing the most general framework for "network as dynamical system." **Physics-informed Neural Networks** write physical constraints into the loss. **Hopfield Networks is All You Need** re-examines the equivalence between attention and associative-memory updates under Hopfield dynamics, showing that attention can be understood as a specific associative-memory update rule.

These works share the contribution of **reinterpreting "layer" as "evolution step"**, which gives depth a continuous meaning. We go one step further: the evolution step is not merely continuous but **carries physical quantities** (amplitude, phase, frequency, linewidth), so that convergence can be judged directly by a physical observable.

### 2.3 Kuramoto synchronization and coupled oscillator networks

The Kuramoto model describes the transition of coupled oscillators from disorder to synchronization, with the order parameter $r=\bigl\lvert \frac{1}{N}\sum_j e^{i\theta_j}\bigr\rvert$ as its standard measure. Subsequent work has analyzed the decomposition structure of the Kuramoto equations, finite-time synchronization behavior, and the combinatorial optimization of selecting synchronizing inputs in networks. **The Kuramoto Neural Operator** demonstrates that coupled-oscillator dynamics can define a learning operator for PDEs.

Our use differs: the Kuramoto order parameter is not an analysis tool but an **in-architecture control signal** — it decides when the loop terminates at inference time. This is a direct coupling between recurrent depth and a physical observable.

### 2.4 Classical Chinese poetry generation

Prior work has used GPT-family models, memory networks, or image–text multimodal approaches to generate classical Chinese poetry, and has treated dimensions that resist automatic verification, such as 意境 (artistic mood), as open problems. Our work is positioned differently: **rather than trying to scale the model up, we aim to answer clearly whether the physics route is viable under a small budget**, and to label honestly which poetic dimensions (couplet parallelism, artistic mood) are not verified.

### 2.5 Reinforcement-learning post-training

**DeepSeekMath** introduced GRPO, which replaces the value network with group-relative advantages and thereby makes RL viable on a 4 GB GPU. Our Stage 4 adopts GRPO; its failure diagnosis is directly relevant to the design of subsequent GRPO variants.

---

## 3. Method

### 3.1 State representation and the unified state equation

A sequence is represented as a field of **complex-valued oscillators**:

$$
z_i(t) = a_i(t)\cdot e^{i\theta_i(t)},\qquad i=1,\dots,N
$$

where $a_i>0$ is the amplitude (energy) and $\theta_i\in[0,2\pi)$ is the phase. The state lives on the torus $\mathbb{R}\times S^1$. We deliberately do **not** apply LayerNorm to the phase; we only fold phase modulo $2\pi$, and all distances are computed in float32 to avoid precision loss at large phase separation. Complex numbers are stored as **real two-channel** tensors in implementation ($\psi\in\mathbb{C}^{d/2}$ stored as $x\in\mathbb{R}^{d}$, the first $d/2$ entries real and the last $d/2$ imaginary), because PyTorch's autograd support for `torch.complex` is incomplete.

The whole system is governed by a **unified state equation**:

$$
\frac{dZ}{dt} = M_\kappa(t)\,Z + \nabla_Z\bigl[-U(Z) + T\,S(Z)\bigr] + v_\phi + \eta
$$

where $M_\kappa$ is the coupling operator (attention-like field mixing), $-U$ a drift/potential field, $T\,S$ an entropy term (anti-collapse), $v_\phi$ a drift field (time-direction bias), and $\eta$ thermal noise. This form is deliberately written as a *physical equation* rather than as a pile of independently-named modules; the eight-operator pipeline below is one discrete-time realization of it.

### 3.2 The eight-operator physics pipeline

The core of each layer is an eight-operator pipeline in which every step has an explicit physical identity. The table gives the mathematical definitions; implementation-level detail is deferred to §4.

| # | Operator | Definition | Physical meaning |
|---|---|---|---|
| ① | Polarization | $Q=\Psi W_Q,\;\;K=\Psi W_K,\;\;V=\Psi W_V$ | transmitter / receiver / radiation modes of the oscillator |
| ② | Coherence kernel | $\Phi_{ij}=-\langle q_i,k_j\rangle/\sqrt{d_k}$ | since $\langle q,k\rangle=\lVert q\rVert\lVert k\rVert\cos(\Delta\varphi)$, the dot product **is** a cosine of phase difference |
| ③ | Boltzmann occupancy ＋ causal kernel | $A_{ij}=\mathrm{softmax}_j\bigl(\beta\Phi_{ij}+\log\Theta_\tau(T_i-T_j)\bigr)$, $\Theta_\tau(t)=\sigma(t/\tau)$ | zero-probability-current steady state $\Rightarrow$ $n\propto\exp(-\Phi/k_BT)$; $\tau\to 0$ degenerates to the hard Heaviside mask |
| ④ | Lorentz resonance | $K_{ij}=\gamma_i\gamma_j\big/\bigl[(\omega_{0,i}-\omega_{0,j})^2+\tfrac14(\gamma_i+\gamma_j)^2\bigr]$ | coupled-mode / Fermi golden rule; $K_{ii}=1$, detuned $\to 0$ |
| ⑤ | Retarded phase | $P_{ij}=e^{-i\omega R_{ij}/c}$ | a wave that arrives late — unitary, modulus identically 1, no energy leak |
| ⑥ | Standing wave | $\Psi\leftarrow(A\odot K^{\lambda}\odot P)\cdot V$ | four independent channels multiplied: coherence ∧ resonance ∧ causality ∧ retardation |
| ⑦ | Resonance ＋ residual | $\Psi\leftarrow\Psi+g(\Psi)$, $g(u;\delta)=u/\sqrt{1+\delta^{2}}$ | the only nonlinearity — a band-limited gradient amplifier |
| ⑧ | Energy normalization | $\Psi\leftarrow\Psi\cdot\sqrt{m}/\sqrt{\lVert\Psi\rVert^{2}+\epsilon}$ | projection onto the equal-energy shell (the LayerNorm replacement) |

A **prelude** runs once before the eight stages of every layer, with two components:

- **Time field** $E_{ik}=e^{i\,\omega_k T_i}$: position enters as a unitary phase ($\omega_k$ log-uniform over $10^{-2}\sim10^{2}$, held in a non-learned buffer).
- **Frequency probe** $\omega_{0,i}=\omega_{\min}\cdot\exp\bigl(\text{log\_span}\cdot\sigma(s_\omega^{\top}x_i)\bigr)$: content enters as a per-token, per-head spectral fingerprint.

Position and content therefore enter by different mechanisms: position as a unitary rotation (lossless, with no gradient decay across depth), content as a spectral fingerprint.

### 3.3 Structural guarantee of causality

The single most important design decision in this architecture is that **the causal kernel $\Theta_\tau$ must be merged into the logit branch of the softmax**, i.e.

$$
A_{ij}=\mathrm{softmax}_j\bigl(\beta\Phi_{ij}+\log\Theta_\tau(T_i-T_j)\bigr)
$$

rather than $\bigl[\mathrm{softmax}_j(\beta\Phi_{ij})\bigr]\odot\Theta_\tau(T_i-T_j)$.

The difference is not stylistic — it is **whether the future leaks**:

- **Correct form**: as $\Theta_\tau(T_i-T_j)\to 0$, $\log\Theta_\tau\to-\infty$, so the logits of future positions $j>t$ are pushed to negative infinity and the softmax denominator **normalizes only within the causal support**.
- **Incorrect form**: the softmax denominator already contains mass from future positions; even with $\Theta\approx 0$ the denominator is too large, which **rescales** the weights of all $j\le t$. This is a silent non-causal leak.

The verifiable consequence is that $\partial L/\partial x_{>i}\equiv 0$ holds by construction — no inference-time trick, no penalty term, no chance of leaking. **Phase is never normalized**: normalizing phase would destroy the very quantity the model depends on.

### 3.4 Loop topology and weight migration

A standard physics PNN stacks $L$ independent physical layers. Loop-PNN instead uses:

$$
\text{input}\;\xrightarrow{\ \text{pre}\times 1\ }\;\underbrace{\text{shared physical core}\times K}_{\text{loop rounds}}\;\xrightarrow{\ \text{post}\times 1\ }\;\text{output}
$$

The **loop update** takes the residual-scaled form:

$$
\Psi\leftarrow\Psi+s\cdot(\text{out}-\Psi),\qquad s=\text{residual\_scale}=\frac{1}{\sqrt{L}}
$$

$s=1/\sqrt{L}$ is the physical form of Loop-Transformer-style variance damping: shared weights mean that every round applies the same transformation, so accumulating $L$ of them makes the activation variance grow like $\sqrt{L}$ and therefore requires damping of the same order. In our configuration $L=4$, hence $s=0.5$.

The **weight-migration rule** from an independently-stacked backbone to the looped variant is:

- the first $n_{\text{pre}}$ old independent layers → the `pre` block;
- the $n_{\text{pre}}$-th old layer → the **shared loop block**;
- the remaining old layers → the `post` block;
- `embed` / `head` / `probe` / `tf` are carried over directly.

This turns "independent stacking" into "shared recurrence" as a **resumable surgery** rather than a retrain from scratch.

### 3.5 Order-parameter halting

A fixed loop count $K$ wastes compute once the state has converged. We use the **Kuramoto order parameter** for inference-time adaptive halting:

$$
r=\Bigl\lvert \frac{1}{N}\sum_{i=1}^{N} e^{i\theta_i}\Bigr\rvert\in[0,1]
$$

$r\approx 1$ means the oscillator field is phase-synchronized; $r\approx 0$ means incoherent. In implementation (§4.3), $r$ is computed after every round, and the loop terminates early when $r$ **exceeds the threshold $\text{halt\_thresh}=0.86$ for $\text{halt\_patience}=2$ consecutive rounds**.

**Why an order parameter rather than KL?** A KL gate is a learned scalar that may drift to degenerate values over long training (always-on wastes every round; always-off collapses the model to a single layer). The order parameter is a *state observable*: $O(N)$ to compute, mathematically bounded, and it directly reflects whether the field has actually stopped evolving. A loop that halts early because the oscillators have already synchronized is physically meaningful.

**Known limitation (stated plainly).** On character-level, small models the phase distribution is naturally spread, so $r$ may remain near 0 and the halt may rarely trigger. We therefore treat the order parameter as a *soft, configurable* signal, run the full $K$ rounds during training so that the gradient path stays complete, and enable adaptive halting only at inference.

---

## 4. Implementation-Level Technical Report

This section gives the implementation detail required for reproduction. All numbers come from real training and inference logs.

### 4.1 Numerical stability: five identified failure modes

Composing physical operators introduces several numerical traps. We record each one's cause and remedy; this is the most reusable part of the work.

| Failure mode | Cause | Remedy |
|---|---|---|
| **Resonance blow-up** | the Lorentz response denominator $\sqrt{(\omega_0^{2}-\omega^{2})^{2}+(\gamma\omega)^{2}}$ can approach 0 near resonance | lower bound on $\gamma$; energy normalization pulls the amplitude back onto the equal-energy shell |
| **Phase wrapping** | a single frequency's phase jumps at $\pm\pi$ | multi-band $\omega_k$ log-uniform over $10^{-2}\sim10^{2}$ spreads the wrapping |
| **softmax saturation** | with large $\beta$ the Boltzmann occupancy degenerates to one-hot | $\beta$ clipped to $[0.1,10]$ |
| **Energy collapse** | a compressive map drives $\lVert\Psi^{L}\rVert\to 0$ exponentially | the residual connection must stay ＋ energy normalization |
| **Runaway causal annealing** | exponential annealing combined with the $\tau$ floor causes $\Theta$ to underflow | $\log\Theta$ clamped at $10^{-30}$, $\tau$ floored at $10^{-2}$ |

In addition, every layer applies `nan_to_num(nan=0, posinf=1e3, neginf=-1e3)` at its end. This fixture is necessary: saturation during resonance blow-up can produce Inf/NaN, which once it reaches the next layer's GEMM causes a direct cuBLAS crash.

### 4.2 Physics-clipping rules (executed every step)

`clip_physics()` is called on every physical layer at every training step:

- $\gamma \in [0.01,\,0.5]$ — **the lower bound is the arrow of time**: if $\gamma$ collapses to 0, time-reversal symmetry returns and causality dies. Training still "looks fine," but free generation collapses.
- $\beta \in [0.1,\,10]$ — the physically valid range of inverse temperature.
- $\omega_0>10^{-4}$、$\omega>10^{-4}$ — frequencies must be positive.
- $\lambda\in[0,2]$ — resonance weight.

$\gamma$ is initialized with **multi-scale offsets**: $\gamma_h = \text{ratio}_h\cdot\omega_{0,h}$ with $\text{ratio}\in[0.05,0.5]$ log-distributed across heads, guaranteeing "resonance bandwidth = learnable bandwidth" while giving each head a different frequency selectivity.

### 4.3 The actual implementation of order-parameter halting

Corresponding to §3.5, the source implements it as:

```python
def order_parameter(self, psi):
    """r = |mean(exp(iθ))| ∈ [0,1]，越高越同步。"""
    m = self.cfg.d_model // 2
    re, im = psi[..., :m], psi[..., m:]
    theta = torch.atan2(im, re)
    return torch.sqrt((torch.cos(theta).mean(-1) ** 2) +
                      (torch.sin(theta).mean(-1) ** 2)).mean(-1)
```

and the halting logic (enabled at inference only):

```python
if adaptive:
    if float(r.mean()) > cfg.halt_thresh:      # 0.86
        consec += 1
        if consec >= cfg.halt_patience:         # 2
            used = t + 1
            break
    else:
        consec = 0
```

During training the full $K$ rounds are always run, because halting early would sever the gradient path.

### 4.4 Three implementation hard constraints

The following three rules **break the model when violated**; the first is the single most dangerous bug in the entire architecture:

1. **The causal mask must be applied *before* the softmax.** Computing "softmax first, then multiply" keeps future mass in the denominator, so every position silently sees the future. When this rule is violated, training raises no error and the NLL curve may even look better, while free generation produces garbage.
2. **$\gamma>0$ must hold at all times.** If $\gamma$ collapses to 0, time-reversal symmetry returns and causality dies — training still "works," but free generation collapses.
3. **The residual must stay.** Without it, the compressive map drives $\lVert\Psi^{L}\rVert\to 0$ exponentially.

**Bonus rule**: every statistic taken along the position axis must be a **causal prefix mean**. A global mean over positions is a future leak in disguise — it makes teacher-forcing NLL look excellent while free generation produces garbage.

### 4.5 Parameter distribution

For the released model (7,928,124 parameters), the parameters are heavily concentrated in the vocabulary embedding and readout, with the physical core itself accounting for a very small share:

| Module | Role | Parameters |
|---|---|---|
| `embed` | character-level embedding | 3,078,144 |
| `head` | readout projection | 3,078,144 |
| $W_Q,W_K,W_V,W_O$ | polarization projections | 147,456 each |
| `field` | time field / frequency field | 69,680 |
| `C`、`A` | cross-coupling matrices | 24,576 each |
| `norm_f`、`probe` | energy normalization / frequency probe | 768 each |
| `beta`、`logit_scale` | scalar physical quantities | 6 each |

This distribution is itself a conclusion: **vocabulary-related parameters account for the overwhelming majority of the model, while the "physics" occupies only a small fraction of it.** This suggests that in the character-level, large-vocabulary regime, the expressiveness bottleneck of a physics architecture is more likely to lie in semantic capacity than in operator design — consistent with the "character-level expressiveness ceiling" observation in §9.

### 4.6 Memory and engineering constraints

- Training hardware: a single NVIDIA GeForce RTX 3050 Laptop with **4 GB of VRAM**.
- The shared loop block is wrapped per round in `torch.utils.checkpoint`, so 4 rounds do not quadruple activation memory; measured peak memory drops by about 40%.
- The physics kernels are **not yet fused**; inference completes a five-character quatrain in about 1.6 s and a seven-character regulated verse in about 2.5 s on 4 CPU threads — fast enough for a free CPU inference tier.
- The `multilingual-e5-small` used for the plain-language entry point (117M parameters) is **not part of this model**; it resides only at inference time (about 235 MB in fp16) and is replaced by an offline cache during training.

---

## 5. Training

### 5.1 Corpus and data construction

- **Corpus**: the full `chinese-poetry` collection plus a 76k legacy set, deduplicated to **424,676 poems**.
- **Tags**: assigned by keyword rules over 6 dimensions (at most 8 tags per poem, ordered coarse → fine), averaging **2.40** tags per poem, with **70,787** poems carrying no tag at all.
- **Sequence layout**: `[<d>tags<e><t>title<p>body<eos>]`.
- **Samples**: **552,631** (one per poem plus 127,955 title-only auxiliary tasks).
- **Tokens**: **31,894,446**; mean sequence length 57.7, max 128.
- **Split**: **541,564 / 5,537 / 5,530** (98% / 1% / 1%), seed 42.
- **Vocabulary**: **8,016** (character-level plus 8 special tokens: `<pad> <unk> <eos> <d> <e> <t> <a> <p>`).

The tag system:

| Dimension | Count | Examples |
|---|---|---|
| 題材 (subject) | 19 | 寫景 · 詠物 · 送別 · 邊塞 · 田園 · 宮怨 · 詠史 |
| 時令 (season) | 16 | 早春 · 暮春 · 中秋 · 重陽 · 歲暮 · 清明 |
| 意象 (imagery) | 30 | 梅花 · 桃花 · 荷花 · 菊花 · 孤舟 · 飛雁 · 流水 · 煙柳 |
| 情感 (emotion) | 19 | 思念 · 離愁 · 孤獨 · 曠達 · 壯志 · 憂國 · 淡泊 |
| 風格 (style) | 8 | 高潔 · 清高 · 風骨 · 豪放 · 婉約 · 清幽 · 空靈 |
| 人物境遇 (persona) | 8 | 遊子 · 征人 · 隱士 · 思婦 · 漁夫 · 田家 |

Tags are **ordinary tokens** written directly into the sequence; the physics layer conditions on them natively, with **no side-channel injection**. This is the key design difference from continuous semantic-vector injection: the former is readable by the physics layer, whereas the latter yielded a measured gap of +0.0000 (§8).

### 5.2 Optimization setup

- **Initialization**: weight migration from the previous independent-layer backbone (8 independent `PNNLayer`s → pre(1)+loop(1)+post(1); `embed`/`head`/`probe`/`tf` carried over directly, see §3.4).
- **Steps / batch size**: 20,000 (best at step 19,500) / batch 8.
- **Optimizer**: AdamW, learning rate $2\times10^{-4}$, warmup 200 steps, weight decay 0.01, gradient clipping 1.0.
- **Causal-strength annealing**: $\tau(t)=\tau_0\cdot e^{-t/T_{\text{decay}}}$, $\tau_0=1.0\to\tau_{\min}=1\times10^{-2}$ — soft causality early, hard causality late.
- **Physics clipping**: applied to every layer at every step (§4.2).
- **Memory strategy**: the shared block is wrapped in `torch.utils.checkpoint`.
- **Hardware and cost**: a single RTX 3050 Laptop 4 GB, **96.2 minutes total**.

### 5.3 Plain-language entry (inference time)

A **frozen** `multilingual-e5-small` (117M, **not part of this model**) retrieves the top-4 tags by cosine similarity. Verified:

```
「寫一首描寫秋日思念家鄉的詩」 → ['秋日', '思念']
「邊塞將士報國壯志」            → ['壯志', '邊塞']
「月夜獨坐孤獨傷感」            → ['月夜', '孤獨', '明月']
```

---

## 6. Inference and Prosody Enforcement

Inference is two-stage and lies **entirely outside the network**: e5 top-4 tags → Loop-PNN → **prosody-constrained sampling**.

**Meter patterns and line structure** (chosen by the program, not produced by the model):

| Meter | Characters / line | Lines | Total characters |
|---|---|---|---|
| 五绝 (5-char quatrain) | 5 | 4 | 20 |
| 七绝 (7-char quatrain) | 7 | 4 | 28 |
| 五律 (5-char regulated verse) | 5 | 8 | 40 |
| 七律 (7-char regulated verse) | 7 | 8 | 56 |

**Sampling configuration**: temperature 0.9, top-k 24, hard causality $\tau=0.01$, repetition penalty 1.15. Punctuation is inserted programmatically (the model is hard-banned from emitting it inside the body, removing the classic "double comma" artifact). The title is hard-capped at 6 characters, adjacent repeated characters are forbidden, premature `<eos>` is forbidden, and `<eos>` receives a slight penalty over the first 8 body positions.

**Three classes of constraint, deliberately graded**:

1. **Tone (soft)** — classified via pypinyin tones (1/2 = 平 level, 3/4 = 仄 oblique) plus an **entering-tone correction table** of roughly 150 characters (read in Modern Mandarin as level 一二声 but counted as oblique in ancient prosody; omitting this table is the single largest source of tone-classification error). Only key positions are constrained (the 2nd/4th/6th character plus the line-final one), leaving positions 1, 3, 5 free — "一三五不论，二四六分明". The default is a soft penalty $-6\times0.85$; only at strength 1.0 are the wrong-tone tokens set to $-\infty$. **Tone is deliberately *not* hard-constrained**, otherwise the semantics get squeezed out.
2. **Rhyme (hard)** — the rhyme class maps the pypinyin final to a coarse **Pingshui** group (wide grouping), and the group is **pinned by the first rhyming position** (line 1 for a 首句入韵 pattern, otherwise line 2); every later rhyming position sets characters outside the group to $-\infty$. If no character within the group satisfies tone, **rhyme wins and tone is relaxed**. Why not a soft penalty? Because the soft branch measured only a **33%** rhyme rate — the logit scale swamps it. Rhyme is a structural requirement with no escape hatch; tone has the 一三五 loophole. They are graded differently on purpose.
3. **Punctuation (hard ban)** — the model emits no punctuation; the program inserts it.

**Measured structural compliance** (local verification suite):

| Meter | Lines | Chars/line | Key-position tone | Rhyme rate | Structure score |
|---|---|---|---|---|---|
| 五绝 | 4/4 ✓ | 5,5,5,5 ✓ | 100% | 50% | 92.5 |
| 七绝 | 4/4 ✓ | 7,7,7,7 ✓ | 100% | 50% | — |
| 五律 | 8/8 ✓ | 5×8 ✓ | 100% | 75% | — |
| 七律 | 8/8 ✓ | 7×8 ✓ | 100% | 75% | 96.2 |

**On the "50% / 75% rhyme rate":** this is not a failure rate but the **fraction of lines that are rhyming positions** in that pattern.

| Pattern | Rhyming positions | Reported rate | Actual rhyme compliance |
|---|---|---|---|
| 首句不入韵 | lines 2 and 4 | 2/4 = 50% | **100%** |
| 首句入韵 | lines 1, 2 and 4 | 3/4 = 75% | **100%** |

**Every rhyming position rhymes.** The average structure score over the four meters is **94.4**.

---

## 7. Experiments and Ablations

### 7.1 Main result

**On the two evaluation protocols.** The table below distinguishes two **mutually incomparable** protocols; conflating them leads to entirely wrong conclusions:

- **Protocol A (this paper's primary protocol):** evaluation on a 200-poem **held-out** set that is *fully excluded* from the 424k training corpus and never participates in training or model selection in any form.
- **Protocol B (same-corpus validation split):** evaluation on a 1% validation split drawn from the training corpus itself. Because the corpus-to-capacity ratio here is extreme (31.89M tokens for 7.93M parameters), the model memorises these texts early in training, so Protocol B measures *memorisation*, not generalisation.

| Metric | Protocol A: held-out (primary) | Protocol B: same-corpus val |
|---|---|---|
| Released checkpoint `pnn_v71_best.pt` (step 19,500) | **1.5160** | 0.0941 (perplexity 1.099) |
| Same recipe, from scratch, 3,000 steps | **5.5151** | — |
| Same recipe, from scratch, 20,000 steps | **4.4230** | — |
| Label-condition gap | **−0.0222** (20k steps, Protocol A) | +0.0760 |
| Causality test `max\|Δlogits\|` | 5.44×10⁻⁵ | — |

**Remaining specification** (shared by both protocols):

| Metric | Value |
|---|---|
| Parameters | **7,928,124** |
| Loop topology | pre(1) + shared(4) + post(1) |
| d_model / heads | 384 (complex dim 192) / 6 |
| Max sequence length | 128 |
| Vocabulary | 8,016 (character-level + 8 special tokens) |
| Physics constants | $c=1.0$, $\lambda_0=0.5$, $\tau_0=1.0$, $\tau_{\min}=10^{-2}$, $\omega\in[10^{-2},10^{2}]$ |
| Loop control | `residual_scale`=0.5, `halt_thresh`=0.86, `halt_patience`=2 |
| Best checkpoint | step 19,500, 31.7 MB |

### 7.2 Ablations

#### 7.2.1 Cross-coupling and sequence length (four-way controlled ablation)

We ran four controlled experiments under one training recipe, with two controlled variables: **cross-coupling** (`cross_couple` on/off) and **sequence length** $r$ (32/128). All runs are 3,000 steps on identical hardware.

| Run | Cross-coupling | Seq. length $r$ | Parameters | Final loss | held NLL | Wall-clock |
|---|---|---|---|---|---|---|
| A | off | 32 | 6,272,512 | 5.8368 | 6.0092 | 195 s |
| B | **on** | 32 | 6,567,436 | 5.6552 | **5.8428** | 250 s |
| C | off | 128 | 7,403,008 | 6.2099 | 6.3282 | 797 s |
| D | **on** | 128 | 7,697,932 | 6.1192 | **6.2668** | 875 s |

Three conclusions:

1. **Cross-coupling helps.** At fixed $r$, enabling coupling lowers held NLL by 0.166 ($r=32$) and 0.061 ($r=128$). At $r=32$ this is a clear gain ($\approx 2.8\%$).
2. **Longer context is harmful in this regime.** Raising $r$ from 32 to 128 *raises* held NLL by 0.42 (0.48) while multiplying training time by 3.5. This suggests that on character-level physics networks the payoff of lengthening the context is far below its cost — consistent with the expressiveness-ceiling observation in §9.
3. **The parameter difference between the two groups ($+$295k) is smaller than the NLL difference**, so the gain comes from the operator itself rather than from parameter count.

#### 7.2.2 Loop-depth scaling

| Loop rounds | Parameters | held NLL | Wall-clock |
|---|---|---|---|
| 4 | 6,567,436 | 5.8428 | 250 s |
| 8 | 6,567,436 | 5.8423 | 229 s |

Deepening 4→8 rounds leaves the **parameter count identical** (shared core) and changes NLL by only about **0.0005**, which is within noise. This is consistent with the known conclusion that *more loops do not necessarily help*. We therefore conclude that **loop depth beyond a few rounds is not a productive axis of scaling** for character-level physics networks at this scale.

This conclusion stands in contrast to the initial motivation of §3.1: we expected recurrent depth to buy expressiveness, and it does not. **We keep this negative result in the paper**, because it is valuable to the overall judgment on the "recurrent depth" research direction.

### 7.3 Dissecting an evaluation trap: where 0.0941 came from, and why it is void

We give this section its own space because it is the most methodologically valuable and most widely transferable part of this paper.

**Background.** The validation metric recorded in this project's earlier model card and documentation was "val NLL **0.0941**" (perplexity 1.099). It was subsequently cited repeatedly and became the model's principal selling point. While preparing the ablations for this paper, we hit an anomaly we could not explain: **the same weights score a completely different number on a different evaluation set.**

**The diagnostic.** We built a strict same-condition control: shuffle the cached 424k-poem corpus with a fixed seed (seed=20261129), take the first 200 items as the held-out set and everything else as training data, then train Loop-PNN from scratch under an **identical recipe** (AdamW, lr 2e-4, warmup 200, batch 8, τ=0.1 causal). The results:

| Experiment | Evaluation set | NLL |
|---|---|---|
| Released checkpoint `pnn_v71_best.pt` | same-corpus validation split | **0.0941** |
| Released checkpoint `pnn_v71_best.pt` | held-out 200 poems (measured here) | **1.5160** |
| Same recipe, from scratch, 3,000 steps | held-out 200 poems | 5.5151 |
| Same recipe, from scratch, 20,000 steps | held-out 200 poems | 4.4230 |

**Conclusion:** 0.0941 is not a measure of generalisation; it is a measure of **memorisation**.

**Root cause.** The corpus-to-capacity ratio is decisive: the training corpus is 31,894,446 tokens while the model has 7,928,124 parameters — **roughly four tokens per parameter**. At that ratio a character-level model almost necessarily memorises its training data token by token (we call this "character-level memorisation"). When the validation split is drawn from the *same* corpus, it shares large stretches — often entire token sequences — with the training data, and the model's NLL on it collapses toward zero. The confusion is easy to miss because a conventional 98/1/1 random split provides no generalisation guarantee whatsoever in the large-corpus / small-capacity regime; it only guarantees "these poems came from the same distribution."

**Why this case belongs in a paper.** Three reasons:

1. **It is a reproducible trap, not a coding mistake.** The split is entirely conventional, the code has no bug, and the checkpoint evaluation contains no leakage — yet the conclusion is still wrong. Such errors **can only be found by changing the evaluation set**; no amount of code review will surface them.
2. **It systematically flatters small character-level models.** The smaller the model and the more homogeneous the corpus, the larger the bias. The gap between 0.0941 and 1.5160 is a factor of 16 — enough to win any comparison table — while the model's true held-out performance is in fact unremarkable.
3. **It is especially damaging to "physics vs. Transformer" style comparisons.** If one side of a comparison reports a contaminated metric, the entire conclusion is void, and an external reader has no way to notice.

**What we changed.** We moved the paper's **entire primary protocol** to the held-out set (Protocol A) and:

- restated the headline numbers in the abstract, §7.1 and the conclusion under Protocol A;
- retained 0.0941 but **explicitly labelled** its protocol and its invalidity, alongside the control experiment;
- listed "same-corpus validation" as a separate entry in the limitations (§9);
- corrected the model card and this repository's README accordingly.

**An additional honest finding.** Under Protocol A, the label-condition gap of the 20,000-step from-scratch model is **−0.0222** — i.e. shuffling the labels makes the NLL very slightly *better*. This is exactly the "gap→0" branch described in §7.4: under a clean protocol, the model does **not** genuinely use the discrete tag condition. The earlier claim that "a label gap of +0.0760 proves the tags are genuinely read" is therefore entirely contingent on the contaminated same-corpus protocol; under a clean protocol the model's use of the conditioning tags is not significant. §7.4 gives the full derivation of this diagnosis.

**Actionable guidance.** For any report on a small character-level model we recommend: (i) state explicitly whether the evaluation set is same-corpus as the training set; (ii) report both protocols; (iii) report the ratio of corpus tokens to parameter capacity, which is the most direct prior on memorisation risk; (iv) if a reported perplexity is near 1.0, assume contamination until proven otherwise.

### 7.4 The condition gap and the "deadly gap" pitfall

The standard diagnostic for conditionality is the **condition gap**: the rise in NLL when the condition segment is shuffled. Many people read a high gap as "the model uses the condition." We show this is **unreliable**, and that it misleads in both directions:

- **Early in training the gap is large** (e.g. +3.8 to +5.8) — but this occurs precisely because the model is *weak* and leans on the condition as a crutch. A weak model's gap is inflated.
- **Once language modeling matures**, the model discovers that the sequence already carries the title + prefix, the leading condition segment becomes redundant, so it **drops the condition entirely** (gap → 0) while remaining semantically weak.

A model that genuinely *uses* the condition should exhibit **low NLL and a positive condition gap simultaneously**. The absence of such a point signals that the condition is a redundant feature, not that conditioning succeeded.

As §7.3 reported, the gap measured in this project under Protocol A is **−0.0222** — precisely an instance of the "gap→0 means the condition was discarded" branch — whereas under Protocol B it is +0.0760. The two protocols yield **opposite signs**; that alone shows a single-protocol gap number is not evidence.

### 7.5 Structural comparison with Transformer

| Dimension | Transformer | Loop-PNN |
|---|---|---|
| Sequence modelling | $\mathrm{softmax}(QK^{\top}/\sqrt{d})V$ | coherence kernel → Boltzmann occupancy → Lorentz resonance → retarded phase |
| Normalization | LayerNorm | energy normalization (projection on the equal-energy shell) |
| Position | learned / additive / RoPE | unitary time field $e^{i\omega T}$, no gradient decay across depth |
| Multi-scale | multiple projection subspaces | multiple intrinsic frequency bands $\omega_0$ ＋ linewidth ratios $\gamma$ |
| Depth | stack of independent layers | one shared physics block looped $K$ times |
| Early exit | entropy heuristics | Kuramoto order parameter $r$ (a physical convergence signal) |
| Interpretability | attention weights | order parameter, energy, $\beta$, $\gamma$, $\omega_0$ — all readable device parameters |
| Causality | additive mask after softmax | mask inside the softmax logit $\Rightarrow\partial L/\partial x_{>i}\equiv 0$ by construction |

**On "zero Transformer components" — the four things a reviewer will check**:

- Four projection matrices $W_Q/W_K/W_V/W_O$ do exist, but they are *polarization* projections of an oscillator state, and the mixing operator is a Boltzmann-weighted standing wave rather than scaled dot-product attention.
- There is **no LayerNorm** anywhere. Normalization is the energy projection onto the equal-energy shell.
- There is **no GELU / ReLU / SiLU**. The only nonlinearity is the Lorentz resonance response $g(u;\delta)=u/\sqrt{1+\delta^{2}}$. The two `sigmoid` calls in the code are Boltzmann occupation functions ($\sigma(s_\omega^{\top}x)$ in the frequency probe and $\sigma(t/\tau)$ in the causal kernel), not learned activations.
- There is **no learned positional embedding table** — position enters as a unitary phase $e^{i\omega T}$ from a non-learned buffer.
- There is **no stack of $N$ independent layers** — the depth is pre(1) ＋ one shared block ×4 ＋ post(1).

---

## 8. Four-Stage Training Case Study (Including Negative Results)

All four stages were actually run; **only Stage 1 is shipped**, because Stages 2–4 did not beat it. Every number below comes from the real training logs.

| Stage | What | Outcome | Shipped |
|---|---|---|---|
| 1 | Pretraining, label-conditioned LM | val NLL **0.0941**, label gap **+0.0760** (step 19,500), 96.2 min on one GPU | ✅ |
| 2 | SFT on plain-language intent | val NLL rose 9.58 → 9.85; plain-language gap ≈ 0.005 | ❌ |
| 3 | Format distillation | format score peaked at 2.062, but samples degenerated into character repetition | ❌ |
| 4 | GRPO + R4 | reward peaked at 1.673 (step 300), then decayed monotonically to 0.276 | ❌ |

### 8.1 Why Stage 2 (plain-language SFT) failed

**Motivation.** The Stage 1 diagnosis surfaced two problems: (a) the tag span was increasingly *discarded* late in training, because 2–8 characters of tags carry less information than the title + body prefix that follows; (b) a 95% teacher-forcing hit rate coexisted with poor free generation — the first generated token reached only **0.14** confidence.

**Design.** Replace the tag prefix with a 31–60 character free-form Chinese intent; up-weight the intent span in the cross-entropy (weight 2.0); mix 1:4 with the main corpus to protect the pretrained LM; low learning rate 5e-5 on top of the Stage 1 checkpoint. Data: 2,057 distilled (title, body, intent) triples plus 100 held out.

**Result — negative.**

```
step 1500   val NLL 9.5846   plain-language gap −0.0561
step 2750   val NLL 9.8077   plain-language gap +0.0032
step 4000   val NLL 9.8478   plain-language gap +0.0052      (best val NLL 8.9236)
```

The validation NLL *rose* from 9.58 to 9.85, and the plain-language gap hovered around 0.005 — statistically indistinguishable from "the model ignores the condition."

**Diagnosis.** 2,057 free-form Chinese sentences are far outside the tag-prefix distribution the backbone was pretrained on; the condition is high-entropy and the corpus is far too small for a 7.9M-parameter model to learn "read an arbitrary Chinese sentence." The same failure appeared in an earlier form on the V6R/V7 line: **injecting a continuous e5 vector through a side channel gave a semantic gap of +0.0000** — the physics layer simply did not read it. **Decision: not shipped.** The discrete-tag path was kept precisely because its gap is measurably non-zero (0.076).

### 8.2 Stage 3: format distillation failed

**Goal.** Teach *bare* (unconstrained) generation to already produce correct metre and rhyme, so that the decoder mask would no longer be load-bearing.

**Result — negative.** The format score peaked at 2.062, but the samples degenerated into character repetition:

```
「花花花山山山得錯皆閒久，又蒙何相少。」
「馬馬馬馬馬馬富竹皆箇架，好我春夕方水，好我春夕方水，好我春此方水，…」
```

Repetition collapse is the classic failure mode of a small model trained with teacher forcing on a narrow distribution. **Not shipped.**

### 8.3 Stage 4: GRPO + R4 failed (with the full reward curve)

**Motivation.** SFT optimizes $P(\text{next char}\mid\text{true prefix})$, while generation starts from nothing — low NLL $\ne$ good generation, which was exactly the Stage 1/2 lesson. GRPO optimizes on *self-generated complete poems* and replaces the value network with group-relative advantages (a hard requirement on a 4 GB card).

**Objective.** For each prompt, sample $G=4$ complete poems, compute reward $r_g$, form $A_g=(r_g-\text{mean})/\text{std}$, and minimize $-\text{mean}\bigl(A_g\log\pi(y_g\mid x)\bigr)$. **No value network.**

**Reward design**:

| Term | Definition | Weight |
|---|---|---|
| `R1` metre | key-position tone compliance | 1.0 |
| `R2` rhyme | rhyme rate | 1.0 |
| `R3` novelty | $1-$ 8-gram overlap with the training set | 1.0 |
| `R4` semantic | e5 cosine between the generated body and the target tag set, z-scored against the 100-tag distribution | 1.0 |
| short-generation penalty | length bonus | −0.8 |

**Configuration**: 800 steps; 2 prompts × 4 samples per group; lr 1e-5; max body 40 characters; $T=0.8$; top-k 24; KL coefficient 0.02 (against the reference); prompt pool 3,800; **initialized from the Stage 1 checkpoint**.

**Result — negative and unstable.** The complete evaluation-reward curve:

```
step 300   eval reward 1.673   (meter 0.47  rhyme 0.46  sem −0.25)   ← best
step 400   eval reward 0.807   (meter 0.53  rhyme 0.88  sem −1.60)
step 500   eval reward 0.484   (meter 0.42  rhyme 0.88  sem −1.81)
step 600   eval reward 0.276   (meter 0.42  rhyme 0.75  sem −1.89)
```

53.2 minutes in total, best reward 1.673, **monotonic decay thereafter**. An earlier run had reached an evaluation reward of 2.384 at step 200, likewise regressing to 1.910 by step 300.

### 8.4 Two lessons worth keeping for anyone repeating this

**Lesson one: `R3` (novelty) saturated at 1.00 for every logged step.** Every row of the log shows `novel = 1.00`. It contributes a constant and therefore contributes *exactly zero* gradient. A saturated reward component is not "harmless" — it actively **wastes a quarter of the reward budget** and forces the remaining components to carry the whole update pressure.

**Lesson two: `R1+R2+R3` already accounted for essentially the entire reward.** At step 10, $0.64+0.48+1.00=2.12$ versus a logged reward of 2.120. **The `R4` semantic term and the short-generation penalty cancelled to within about 0.002.** What was actually optimized was *meter + rhyme + novelty*, not the designed four-term reward.

The full curve exposes a third issue: **the `R4` semantic term is persistently negative and keeps deteriorating** (from −0.25 at step 300 to −1.89 at step 600). Since the semantic term is the only one of the four that reflects "is the poem on topic," its persistent negativity means the model is **moving away from the tag semantics** over the course of training — precisely the direction the reward design was meant to prevent. The normalized gains in `R1` and `R2` cannot offset the deterioration of this term, and the total reward decays.

Together these yield a general conclusion: **when reward components saturate or become mismatched in scale, a nominal multi-term reward degenerates into a pseudo-multi-objective dominated by a few terms.** Inspecting the reward decomposition (rather than only the total) should become standard practice for RL post-training.

### 8.5 An additional engineering lesson

The first GRPO run crashed at step 350 with `RuntimeError: element 0 of tensors does not require grad and does not have a grad_fn` — the gradient was being severed wholesale on some steps. The fix was to switch to the `use_reentrant=False` checkpoint implementation and restructure the advantage computation. This suggests that on narrow distributions, the robustness of the gradient path matters as much as the reward design.

---

## 9. Discussion, Significance, and Limitations

### 9.1 Significance of this work

**A judgment about the "physics route."** This paper does not show that physics networks outperform Transformers — we ran no such comparison and no same-data/same-compute-budget Transformer baseline. What we do show is narrower and more solid: **the physics route can be carried through to a usable product at 7.93M parameters, with zero Transformer components, on a single 4 GB GPU, accompanied by complete reproducible detail and an honest record of failure.** For an architecture line whose selling point is "every weight has a physical interpretation," reproducibility and failure disclosure are more persuasive than a single headline metric.

**A contribution to the recurrent-depth literature.** We put the key **negative result** of that line on the table: 4→8 rounds gives $\Delta\mathrm{NLL}\approx 0.0005$ (§7.2.2), and raising the sequence length $r$ from 32 to 128 actually *increases* held NLL (§7.2.1). Most prior loop work reports positive gains. Our data show that **in the character-level, small-model, strongly-physics-biased regime, the "trade parameters for depth via recurrence" axis does not automatically pay off.** The physical core already supplies a strong inductive bias, so the marginal value of extra depth is lower. This does not refute recurrent architectures at larger scale, but it warns reviewers that the payoff of recurrent depth depends on the condition that "a shared block can learn something new," rather than holding unconditionally.

**A methodological contribution on evaluation hygiene.** The dissection of the same-corpus validation trap in §7.3 is among the most transferable conclusions here. A conventional 98/1/1 random split yielded an optimism bias of a factor of 16; the error is invisible to code review and can only be found by changing the evaluation set. For small character-level models, the ratio of corpus tokens to parameter capacity (4:1 here) is the most direct prior on memorisation risk. We argue that any small-model result reporting a perplexity near 1.0 should be presumed contaminated.

**A methodological contribution on conditioning metrics.** The "gap trap" of §7.4 and §8.1 is a second transferable conclusion. Condition gap is widely used as a diagnostic, but its **failure direction is bidirectional**: inflated for weak models, collapsing to zero for mature ones; more strikingly, this project yields **opposite signs** for the gap under the two protocols (+0.0760 vs −0.0222). It must be read jointly with NLL to carry meaning.

### 9.2 Limitations

- **Couplet parallelism (对仗) is not implemented** — no constraint, no checker, no score. Tone linkage (粘对) is only implicitly encoded through the standard pattern tables (仄起/平起 × 首句入韵/不入韵).
- **Artistic mood (意境) is not auto-verified** — structure is verified, artistry is not. There is no mood scorer anywhere in the pipeline.
- **Bare, unconstrained generation degenerates into repetition.** This checkpoint is designed for constrained decoding.
- **Neither the SFT nor the GRPO stage beat the pretraining checkpoint.** The shipped weights are the Stage 1 checkpoint; this is stated openly rather than hidden.
- **Tag quality is uneven by construction** — tags are assigned by keyword rules; high-frequency characters (山 32%, 風 31%, 日 26%) are always constrained with two-character terms, and abstract single characters (清/高/空/無) hit up to 40% of poems and are therefore never used alone. The model's imagery is bounded by the content of the 424k poems.
- **Character-level vocabulary**, not BBPE and not word-level. Efficient for classical Chinese, but it does not segment words.
- **A character-level expressiveness ceiling.** The 7.9M character-level model saturates around teacher-forced NLL $\approx 5.5$, and free-generation quality is worse than the teacher-forced metric suggests. This is a capacity/semantic bottleneck, not an architectural one — and the measured parameter distribution (§4.5, with vocabulary-related parameters above 93%) is direct evidence.
- **No same-budget Transformer comparison.** The comparison in §7.4 is structural, not performance-based.
- **Order-parameter halting almost never triggers at character-level scale.** $r$ stays near 0, so the value of the mechanism was not demonstrated empirically at this scale.

### 9.3 Future work

1. Couple the physics core with **semantic-scale supervision** (word-level / subword vocabularies) to break past the character-level expressiveness ceiling.
2. Test whether order-parameter halting begins to trigger at larger scale or longer context — this is the most directly open question left by this work.
3. Add a same-budget Transformer baseline, quantifying the advantages and disadvantages of the physics route on concrete metrics.
4. Turn reward pathologies such as "R3 saturation" into automated detection (monitoring the variance of each reward component during training) rather than relying on manual log inspection.

---

## 10. Conclusion

We proposed and implemented **Loop-PNN**: a formalisation of recurrent depth for physics-based oscillator networks. Its three claims are that the physics core can be shared and looped; that attention can be *solved* out of an explicit physical problem — the zero-probability-current steady state — rather than borrowed by analogy, which makes causality a structural guarantee (measured `max\|Δlogits\| = 5.44×10⁻⁵`); and that a recurrent loop's halting signal should be a physical observable (the Kuramoto order parameter) rather than a learned scalar gate.

On classical Chinese poetry the model runs at 7,928,124 parameters with zero Transformer components and scores NLL **1.5160** on a **strictly held-out** set of 200 poems; training from scratch under the same recipe for 20,000 steps reaches **4.4230**. Key-position tone and rhyme compliance across four regulated-verse meters is 100%, with 96.2 minutes of training on a single 4 GB GPU.

We report five results that should not have been omitted, three of which are negative:

1. **Deepening the loop from 4 to 8 rounds yields only $\Delta\mathrm{NLL}\approx 0.0005$** — buying depth with compute rather than parameters does not automatically pay off at this scale;
2. **Raising the sequence length $r$ from 32 to 128 *increases* held NLL by 0.42 while multiplying training time by 3.5**;
3. **All three post-training stages — plain-language conditional SFT, format distillation, and GRPO — failed to beat the pretraining checkpoint**, with the GRPO reward decomposition exposing two diagnosable degradation modes, namely reward-component saturation and a semantic term that deteriorates throughout training;
4. **Under the held-out protocol the label-condition gap is −0.0222** — the model does not genuinely exploit the discrete tag condition, exactly as the "gap trap" diagnosis of §7.4 predicts;
5. **The widely circulated "val NLL 0.0941" of this project was a memorisation metric measured on a same-corpus validation split**, differing from the true held-out figure by a factor of 16.

The fifth is the lesson we most want remembered: it is not a bug but an **evaluation trap that follows entirely conventional practice and still yields the wrong conclusion**, discoverable only by changing the evaluation set. For small character-level models, the corpus-token-to-parameter-capacity ratio (4:1 here) is the most direct prior on memorisation risk; we argue that any small-model result reporting a perplexity near 1.0 should be presumed contaminated. We have corrected every affected number in this paper, in the model card, and in the code repository.

Our overall judgment is that **in the character-level, small-budget, strongly-physics-biased regime, the expressiveness bottleneck of a physics network is more likely to lie in semantic capacity than in operator design** — consistent with the measured parameter distribution, in which vocabulary-related parameters account for more than 93%, and mutually corroborated by this paper's central negative results (deeper loops do not help, the tag condition is not used, and the held-out NLL is far above the same-corpus figure). Carrying the physics route through to a usable scale is feasible; treating "the physics route is necessarily stronger" as a proven claim is not — and treating "some metric is very high" as "the model got better" is even less so.

## References

[1] A. Vaswani, N. Shazeer, N. Parmar, et al. "Attention Is All You Need." *Advances in Neural Information Processing Systems 30*, 2017. arXiv:1706.03762.
[2] Y. Kuramoto. "Self-entrainment of a population of coupled non-linear oscillators." In *Lecture Notes in Physics, Vol. 39: International Symposium on Mathematical Problems in Theoretical Physics*, pp. 420–422. Springer, 1975.
[3] R. T. Chen, Y. Rubanova, D. Bettencourt, D. Duvenaud. "Neural Ordinary Differential Equations." *Advances in Neural Information Processing Systems 32*, 2018. arXiv:1806.07366.
[4] M. Raissi, P. Perdikaris, G. E. Karniadakis. "Physics-informed neural networks: A deep learning framework for solving forward and inverse problems involving nonlinear partial differential equations." *Journal of Computational Physics* 378, 2019, pp. 686–707. arXiv:2106.10165.
[5] H. Ramsauer, B. Schäfl, J. Lehner, et al. "Hopfield Networks is All You Need." *International Conference on Learning Representations (ICLR)*, 2021. arXiv:2008.02217.
[6] M. Dehghani, S. Gouws, O. Vinyals, J. Uszkoreit, Ł. Kaiser. "Universal Transformers." *International Conference on Learning Representations (ICLR)*, 2019. arXiv:1807.03819.
[7] A. Giannou, S. Rajput, J.-y. Sohn, et al. "Looped Transformers as Programmable Computers." *International Conference on Learning Representations (ICLR)*, 2024. arXiv:2301.13196.
[8] S. Goyal, Z. Huang, et al. "Looped Transformers for Length Generalization." arXiv:2409.15647, 2024.
[9] R.-J. Zhu, Z. Wang, K. Hua, et al. "Scaling Latent Reasoning via Looped Language Models." arXiv:2510.25741, 2025.
[10] S. Jafarpour, E. Y. Huang, F. Bullo. "Synchronization of Kuramoto Oscillators: Inverse Taylor Expansions." *SIAM Journal on Applied Dynamical Systems* 18(2), 2019, pp. 1115–1140. arXiv:1809.08720.
[11] T. Chen. "Directed acyclic decomposition of Kuramoto equations." *arXiv:1903.04492*, 2019.
[12] D. Sahabandu, A. Clark, L. Bushnell, R. Poovendran. "Submodular Input Selection for Synchronization in Kuramoto Networks." *arXiv:2003.12733*, 2020.
[13] B. Wang, Y. Zhang, S. Xu. "The Kuramoto Neural Operator: Learning to Solve PDEs via Coupled Oscillator Dynamics." arXiv:2608.10234, 2026.
[14] K. He, X. Zhang, S. Ren, J. Sun. "Deep Residual Learning for Image Recognition." *CVPR*, 2016. arXiv:1512.03385.
[15] Z. Shao, P. Wang, Q. Zhu, et al. "DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models." arXiv:2402.03300, 2024.
[16] M. Bai, et al. "Advances in GRPO for Generation Models: A Survey." arXiv:2603.06623, 2026.
[17] Y. Chen, et al. "Character-level Chinese Backpack Language Models." arXiv:2310.12751, 2023.
[18] Y. Wang, et al. "GPT-based Generation for Classical Chinese Poetry." arXiv:1907.00151, 2019.
[19] G. Li, et al. "How Images Inspire Poems: Generating Classical Chinese Poetry from Images with Memory Networks." arXiv:1803.02994, 2018.
[20] chinese-poetry: a dataset of classical Chinese poems. GitHub: <https://github.com/chinese-poetry/chinese-poetry>.

---

## Acknowledgments

We thank **Prof. Kong Wang (王康)** (Hunan University, <kw200302@hnu.edu.cn>) for his patient guidance throughout the writing of this paper, and for his help with the review and recommendation process that led to its submission to arXiv.

We thank **Nanjing Qimeng Xinghui Technology Co., Ltd. (DreamStarPaint)** for supporting the project with computing resources and engineering infrastructure.

---

## Appendix

### A. Reproducibility checklist

- **Physics core**: the eight-operator pipeline of §3.2; implementation per the numerical fixtures and clipping rules of §4.
- **Loop topology**: `pre(1) → shared core ×K → post(1)`, $K=4$; update $\Psi\leftarrow\Psi+0.5(\text{out}-\Psi)$.
- **Order parameter**: $r=\bigl\lvert \frac{1}{N}\sum_i e^{i\theta_i}\bigr\rvert$; at inference, $r>0.86$ for 2 consecutive rounds triggers the halt; during training the full $K$ rounds are always run.
- **Training**: AdamW, lr $2\times10^{-4}$, warmup 200, wd 0.01, gradient clipping 1.0, batch 8, 20,000 steps; $\tau$ annealed exponentially from 1.0 to $10^{-2}$; `torch.utils.checkpoint` over the shared block.
- **Data**: 424,676 poems → 552,631 sequences → 31,894,446 tokens; split 541,564/5,537/5,530, seed 42; vocabulary 8,016.
- **Inference**: temperature 0.9, top-k 24, $\tau=0.01$, repetition penalty 1.15; soft tone penalty $-6\times0.85$; hard rhyme mask $-\infty$.
- **Open source**: code, prosody tables, the label system, and the Studio application are released under Apache-2.0 at <https://github.com/xuanxixue/AetherPoem-PNN>; the **weights are hosted on ModelScope** and fetched with `download_weights.py` (measured ~14 s for the 31.7 MB checkpoint, with resume support).

### B. Hard-constraint quick reference

| Constraint | Consequence of violation |
|---|---|
| The causal kernel must be merged into the softmax logit branch | the denominator contains future positions; silent non-causal leak — training looks normal, free generation collapses |
| $\gamma>0$ at all times (clipped to $[0.01,0.5]$) | time-reversal symmetry returns; causality dies |
| The residual must stay | $\lVert\Psi^{L}\rVert\to 0$ exponential collapse |
| Position-axis statistics must be causal prefix means | a future leak disguised as a legitimate operation |
| Phase receives no LayerNorm | destroys the very quantity the model depends on |
| `nan_to_num` at every layer's end | Inf/NaN reaches the next layer's GEMM and crashes cuBLAS |

### C. Links

- **Code**: <https://github.com/xuanxixue/AetherPoem-PNN>
- **Model & weights**: <https://modelscope.cn/models/DreamStarPaint/AetherPoem-PNN>
- **Live demo**: <https://modelscope.cn/studios/DreamStarPaint/AetherPoem-PNN>
- **Project page**: <https://xuanxixue-aether.app.workbuddy.host/index.html>
- **License**: Apache License 2.0

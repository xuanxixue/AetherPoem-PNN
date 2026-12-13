# -*- coding: utf-8 -*-
"""AetherPoem-V7：Loop PNN 诗词生成器（对接 e5-small 117M）。

═══════════════════════════════════════════════════════════════════════
设计动机：为什么放弃"V6 + 自训嵌入模型"路线
═══════════════════════════════════════════════════════════════════════
V6 的语义理解能力差。V6R/V7 试过自训 Loop PNN 嵌入模型（2057 条白话蒸馏），
Recall@1 做到 0.998，但仍有三个硬伤：

  1. **域窄**：教师只有 2057 首古诗正文的 e5 向量，学到的是"古诗→古诗"的
     相似度，不是"白话→古诗"的通达语义。用户输入是任意白话，分布外。
  2. **体量悬殊**：117M 教师 vs 14M 学生，蒸馏只能带走教师的输出分布，
     带不走中间表征、注意力结构、层级动力学。
  3. **架构没变**：骨干还是 PNN 的 8 层独立物理块，语义进不去物理层，
     只能在 logits 上外挂偏置 —— 物理层被迫无视它（实测 real==shuffle）。

本文件的做法：**直接把 e5-small 117M 当语义前端，Loop PNN 当生成器**。
  - 语义理解（117M 的通用中文语义能力）→ e5-small，零训练成本、零蒸馏损失；
  - 诗词生成（物理动力学）→ Loop PNN；
  - 两者通过一个**物理层原生的语义接口**耦合。

═══════════════════════════════════════════════════════════════════════
架构
═══════════════════════════════════════════════════════════════════════

  白话意图 ──[e5-small 117M, 冻结]──> z ∈ R^384, L2 归一
                                        │
                                        │  语义→物理接口
                                        ▼
                            ┌───────────────────────────┐
                            │  z → K 个"语义记忆位置"    │
                            │  (复振子初态 ψ_mem)        │
                            └───────────────────────────┘
                                        │
  [语义记忆 K] + [<t>标题<p>正文]  ──>  ψ (B, K+N, d)
                                        │
                              时间场 + 频率探针
                                        │
                        ┌───────────────┴───────────────┐
                        │  Loop PNN 骨干                 │
                        │  ├ pre 块 ×1                   │
                        │  ├ 共享物理块 × L 圈 ← 循环主体 │
                        │  │   每圈: 相干/共振/因果/推迟  │
                        │  │   序参量 r_t → 自适应停机    │
                        │  ├ post 块 ×1                  │
                        └───────────────┬───────────────┘
                                        │
                              能量归一 → head → logits

═══════════════════════════════════════════════════════════════════════
三个关键设计
═══════════════════════════════════════════════════════════════════════

【A】语义记忆位置（Semantic Memory Positions）——不是前缀 token
──────────────────────────────────────────────────────────────
旧 V7 把 z 投影成 K 个"伪 token"拼到序列前面。那样做的致命问题是：
这些位置和真 token 混在同一个 attention 里，模型可以**只看 token 不看记忆**，
z 就退化成一个可有可无的旁路（实测消融 real==shuffle）。

本设计让语义记忆成为**独立的物理对象**：
  - 它们不占 token 位置，不参与词表 softmax；
  - 记忆段与正文段**分别做能量归一**再合并，记忆不因位置靠后被稀释；
  - 每一层的相干核 Φ = −QK†/√d 里，记忆位置的 K 与所有正文位置做内积，
    相当于"语义调制场"：正文每个 token 的注意力权重都会被 z 的内容重塑。
    这是**物理层原生**的语义注入，不是外挂偏置。

【B】Loop：共享物理块循环 + 序参量自适应停机
──────────────────────────────────────────────────────────────
Loop Transformer 的核心是"用循环换深度"。PNN 的共享块天然适合：
  - 同一组物理参数 (W_q,W_k,W_v,W_o,β,γ,ω0,ω,λ) 循环 L 圈；
  - **残差缩放**：Loop Transformer 用 x/sqrt(L) 抑制权重共享带来的方差爆炸，
    这里改成物理形式：ψ ← ψ + (1/√L)·(out − ψ)；
  - **序参量 r_t = |mean(exp(iθ))|** 作停机信号：r 高 = 相位同步 = 语义收敛。
    训练时固定跑 L 圈（保证梯度完整），推理时 r 连续超阈就提前停 → 自适应计算深度。
    这是 PNN 独有的停机信号，Transformer 做不到。

【C】decoder 输入不含意图 token
──────────────────────────────────────────────────────────────
序列只有 [<t>标题<p>正文]。意图文本只通过 e5 → z 这一条路进来。
好处：模型**没有别的捷径**拿到语义，必须学会读 z。
这直接解决了 V6R 时代"语义 gap 只有 0.72"的问题。

═══════════════════════════════════════════════════════════════════════
显存预算（RTX 3050 Laptop 4GB）
═══════════════════════════════════════════════════════════════════════
  e5-small 117M fp16 ≈ 235MB   ← 仅推理时驻留，训练时用离线缓存
  Loop PNN 骨干 ≈ 12M 参数 ≈ 48MB
  记忆 K=4，序列 128，batch 6 → 激活约 1.2GB
  梯度检查点：循环块按圈 checkpoint → 峰值显存降 40%
"""
from __future__ import annotations

import json
import math
import os
import sys
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from pnn_core import (PNNLayer, TimeField, FrequencyProbe, energy_norm,
                      c_abs_sq)

ROOT = str(__import__("pathlib").Path(__file__).resolve().parent.parent)
DATA = f"{ROOT}/weights"


# ======================================================================
# 配置
# ======================================================================
@dataclass
class LoopPNNConfig:
    # --- 词表/序列 ---
    vocab_size: int = 8016
    max_seq_len: int = 128
    pad_id: int = 0

    # --- Loop PNN 骨干 ---
    d_model: int = 384          # 实双通道宽，复维度 m = d/2
    n_heads: int = 6
    n_pre: int = 1              # 前置独立块
    n_post: int = 1             # 后置独立块
    n_loops: int = 4            # 共享物理块循环圈数 ← Loop 的"深度"

    # --- 物理 ---
    c: float = 1.0              # 推迟相位的传播速度
    lam: float = 0.5            # 共振核权重初值
    tau0: float = 1.0           # 因果锐度初值
    tau_min: float = 0.01
    w_min: float = 1e-2
    w_max: float = 1e2

    # --- 语义接口 ---
    sem_dim: int = 384          # e5-small 输出维度
    n_memory: int = 4           # 语义记忆位置数 K
    mem_gain: float = 3.0       # 记忆段能量放大（相对单个 token）

    # --- Loop 控制 ---
    residual_scale: float = 0.5      # 残差缩放（1/√L 量级）
    halt_thresh: float = 0.86       # 序参量停机阈值（推理时）
    halt_patience: int = 2          # 连续超阈多少圈才停

    # --- 训练 ---
    use_ckpt: bool = False

    def to_dict(self):
        return dict(self.__dict__)

    @staticmethod
    def from_dict(d):
        return LoopPNNConfig(**{k: v for k, v in d.items()
                                if k in LoopPNNConfig.__dataclass_fields__})


# ======================================================================
# 语义记忆位置
# ======================================================================
class SemanticMemory(nn.Module):
    """z → K 个语义记忆位置（复振子初态）。

    这不是 token：它不占词表位置、不参与 softmax。
    它是一组"常驻振荡子"，其初态由 z 决定，后续每一层都参与相干核计算，
    从而把 z 的内容重塑进正文每个位置的注意力权重里。

    能量处理：记忆段与正文段**分别做能量归一**，再合并。
    这样记忆不会因为位置靠后而能量被稀释。

    ⚠️ 初始化教训（V7 首版踩坑）：
       末层 Linear 零初始化会让 net(z) ≡ 0，记忆位置退化成**与 z 无关的常数**，
       于是模型完全读不到 z —— 实测语义 gap 恒为 +0.0000。
       正确做法：零初始化只作用在**残差分支**上，
       让 z 的通路本身保持正常梯度（可学），只是初始时不大幅扰动预训练骨干。
    """

    def __init__(self, cfg: LoopPNNConfig):
        super().__init__()
        d = cfg.d_model
        self.cfg = cfg
        # z 的主干通路：正常初始化（必须真的有梯度！）
        # ⚠️ 物理纯净性：非线性用玻尔兹曼饱和 σ(·)，与白皮书因果核
        #    Θ_τ=σ(t/τ)、频率探针 ω0=ω_min·exp(σ(·)) 同源的占据统计，
        #    不用 GELU（那是 Transformer 的经验激活函数，无物理身份）。
        self.trunk = nn.Sequential(
            nn.Linear(cfg.sem_dim, 512),
            nn.Sigmoid(),
            nn.Linear(512, cfg.n_memory * d),
        )
        # 残差分支：零初始化，初始时不影响预训练骨干，但立刻可学
        self.res = nn.Linear(cfg.sem_dim, cfg.n_memory * d)
        nn.init.zeros_(self.res.weight)
        nn.init.zeros_(self.res.bias)
        # K 个位置的身份偏置（可学习），让 K 个位置学会分工
        self.pos = nn.Parameter(torch.randn(cfg.n_memory, d) * 0.02)
        # 主干输出整体缩放：初始时语义注入幅度小，防止打乱预训练骨干；
        # 但通路真实存在（trunk 有梯度），模型很快会自己放大有用信号。
        # ⚠️ 0.1 太小 —— 实测 memory 差异仅 0.09，被 backbone 的
        #    逐层 energy_norm 压到淹没。改 1.0 让语义有真实量级。
        self.trunk_scale = nn.Parameter(torch.tensor(1.0))

    def forward(self, z):
        """z:(B, sem_dim) → (B, K, d) 语义记忆初态（未归一）。"""
        B = z.shape[0]
        K, d = self.cfg.n_memory, self.cfg.d_model
        m = self.trunk(z).view(B, K, d) * self.trunk_scale
        m = m + self.res(z).view(B, K, d)
        return m + self.pos.unsqueeze(0)


# ======================================================================
# Loop PNN 骨干
# ======================================================================
class LoopPNNBackbone(nn.Module):
    """Loop 结构的 PNN 骨干：pre 块 → 共享物理块 ×L 圈 → post 块。

    与普通 PNN 的差别只有一处：**共享块循环**。
    循环体内每圈做同一件事，差别在于：
      - 残差缩放 residual_scale：抑制共享权重导致的方差累积；
      - 序参量 r_t 记录：每圈后算一次，用于推理时自适应停机；
      - 停机时返回已生成的 logits 与实际圈数。
    """

    def __init__(self, cfg: LoopPNNConfig):
        super().__init__()
        self.cfg = cfg
        d, m, h = cfg.d_model, cfg.d_model // 2, cfg.n_heads

        self.embed = nn.Embedding(cfg.vocab_size, d)
        nn.init.normal_(self.embed.weight, std=1.0 / math.sqrt(d))

        self.tf = TimeField(m, cfg.max_seq_len, cfg.w_min, cfg.w_max)
        self.probe = FrequencyProbe(d, h, cfg.w_min, cfg.w_max)

        self.pre = nn.ModuleList([PNNLayer(d, h, cfg.c, cfg.lam)
                                  for _ in range(cfg.n_pre)])
        self.loop = PNNLayer(d, h, cfg.c, cfg.lam)      # 共享循环块
        self.post = nn.ModuleList([PNNLayer(d, h, cfg.c, cfg.lam)
                                   for _ in range(cfg.n_post)])
        self.norm_f = energy_norm
        self.head = nn.Linear(d, cfg.vocab_size, bias=False)
        nn.init.normal_(self.head.weight, std=1.0 / math.sqrt(d))
        self.tau = cfg.tau0

    def set_tau(self, tau):
        self.tau = float(tau)

    def clip_physics(self):
        for m in list(self.pre) + [self.loop] + list(self.post):
            m.clip_physics()

    def order_parameter(self, psi):
        """序参量 r = |mean(exp(iθ))| ∈ [0,1]，越高越同步。"""
        m = self.cfg.d_model // 2
        re, im = psi[..., :m], psi[..., m:]
        theta = torch.atan2(im, re)
        return torch.sqrt((torch.cos(theta).mean(-1) ** 2) +
                          (torch.sin(theta).mean(-1) ** 2)).mean(-1)

    def forward(self, psi, w0=None, tau=None, causal=True,
                return_stats=False, adaptive=False):
        """
        psi: (B,N,d) 复振子初态（含语义记忆位置在前）
        返回 logits (B,N,V)；adaptive=True 时额外返回实际圈数与 r 序列。
        """
        cfg = self.cfg
        B, N, _ = psi.shape
        dev = psi.device

        if w0 is None:
            content = torch.cat([psi[..., :cfg.d_model // 2],
                                 psi[..., cfg.d_model // 2:]], dim=-1)
            w0 = self.probe(content)
        psi = self.tf(psi)
        T = torch.arange(N, device=dev, dtype=psi.dtype)
        tau_now = self.tau if tau is None else tau

        stats = []
        for layer in self.pre:
            psi = layer(psi, w0, T, tau_now, causal)
            if return_stats:
                stats.append(self._stat(psi, layer))

        # ---- 共享物理块循环 ----
        rs = []
        scale = cfg.residual_scale
        used = cfg.n_loops
        consec = 0
        for t in range(cfg.n_loops):
            if cfg.use_ckpt and self.training:
                out = torch.utils.checkpoint.checkpoint(
                    self.loop, psi, w0, T, tau_now, causal, use_reentrant=False)
            else:
                out = self.loop(psi, w0, T, tau_now, causal)
            # 残差缩放：ψ ← ψ + scale·(out − ψ)  —— Loop Transformer 式
            psi = psi + scale * (out - psi)
            r = self.order_parameter(psi)
            rs.append(r)
            if return_stats:
                stats.append(self._stat(psi, self.loop))
            # 自适应停机（仅推理）
            if adaptive:
                if float(r.mean()) > cfg.halt_thresh:
                    consec += 1
                    if consec >= cfg.halt_patience:
                        used = t + 1
                        break
                else:
                    consec = 0
        for layer in self.post:
            psi = layer(psi, w0, T, tau_now, causal)
            if return_stats:
                stats.append(self._stat(psi, layer))

        psi = self.norm_f(psi)
        logits = self.head(psi)
        if adaptive:
            return logits, {"r": torch.stack(rs, -1), "n_loops_used": used}
        if return_stats:
            return logits, {"stats": stats, "tau": tau_now, "omega0": w0,
                            "r": torch.stack(rs, -1)}
        return logits

    @staticmethod
    def _stat(psi, layer):
        with torch.no_grad():
            return {"energy": float(c_abs_sq(psi).mean()),
                    "beta": float(layer.beta.clamp(0.1, 10.0).item()),
                    "lam": float(layer.lam.item())}


# ======================================================================
# 完整 V7 模型
# ======================================================================
class LoopPNNV7(nn.Module):
    """Loop PNN + e5 语义接口。

    forward(input_ids, z)  → logits
    序列只含 [<t>标题<p>正文]；语义全部来自 z。
    """

    def __init__(self, cfg: LoopPNNConfig):
        super().__init__()
        self.cfg = cfg
        self.backbone = LoopPNNBackbone(cfg)
        self.memory = SemanticMemory(cfg)
        # 门控：语义记忆强度（标量，可学习）
        # 非线性同样是玻尔兹曼饱和 σ(·)（占据统计），不用 GELU
        self.mem_gate = nn.Sequential(
            nn.Linear(cfg.sem_dim, 64), nn.Sigmoid(), nn.Linear(64, 1))
        nn.init.zeros_(self.mem_gate[-1].weight)
        nn.init.zeros_(self.mem_gate[-1].bias)

        # ---- 直通语义偏置（保证 z 一定影响输出）----
        # 记忆位置提供深层调制，但那条通路可能学不动（尤其预训练骨干
        # 已形成强先验）。这里给一条**直接**的 z→词表偏置通路：
        #   bias = sem_bias(z) ∈ R^V，按门控 g(z) 缩放后加到主序列 logits。
        # 这不是唯一的语义通路（记忆位置仍在），而是"语义绝不被忽略"的兜底。
        # sem_bias 用低秩分解（384 → 128 → V），避免 384×8016 的参数浪费。
        #
        # ⚠️ 初始化教训：输出层若零初始化，z 对 logits 的一阶影响恒为 0
        #    （实测 sem_bias 差异 = 0.0，语义 gap = +0.0000）。
        #    正确做法：输出层用**小随机初始化**（std=0.01），
        #    既让 z 有真实通路，又不显著扰动预训练骨干。
        self.sem_bias = nn.Sequential(
            nn.Linear(cfg.sem_dim, 128, bias=False),
            nn.Linear(128, cfg.vocab_size, bias=False),
        )
        nn.init.normal_(self.sem_bias[0].weight, std=0.02)
        nn.init.normal_(self.sem_bias[1].weight, std=0.01)
        self.eos_id = None
        self.p_id = None
        self.eos_suppress_steps = 8
        self.eos_penalty = 8.0
        self.sem_bias_scale = 1.0

    def set_tau(self, tau):
        self.backbone.set_tau(tau)

    def clip_physics(self):
        self.backbone.clip_physics()

    def forward(self, input_ids, z, attention_mask=None, tau=None,
                causal=True, return_stats=False, adaptive=False):
        """
        input_ids: (B,N)  [<t>标题<p>正文]
        z:         (B,384) e5 语义向量（L2 归一）
        返回 logits (B,N,V)（含语义记忆位置的 logits，调用方取 [:, K:]）
        """
        cfg = self.cfg
        B, N = input_ids.shape
        K = cfg.n_memory
        assert N + K <= cfg.max_seq_len, \
            f"序列 {N} + 记忆 {K} 超出 {cfg.max_seq_len}"

        if attention_mask is None:
            attention_mask = (input_ids != cfg.pad_id).float()

        # ---- 1. token → 复振子初态 ----
        psi_tok = self.backbone.embed(input_ids)          # (B,N,d)

        # ---- 2. 语义记忆位置 ----
        mem = self.memory(z)                              # (B,K,d)

        # ---- 3. 分段能量归一后合并 ----
        # ⚠️ 能量处理的关键：记忆段若与正文段等权合并，它的相对幅度
        #    只有 √(K/(K+N)) ≈ 0.18，被正文淹没（实测 memory 差异 0.09
        #    vs logits 尺度 ~10，语义被完全抹掉）。
        #    这里给记忆段一个独立放大系数 mem_gain，让它成为
        #    "强语义场"：相干核里记忆位置的 K 与正文位置的内积
        #    足够大，才能真正重塑正文的注意力分布。
        psi_tok = energy_norm(psi_tok)
        mem = energy_norm(mem) * self.cfg.mem_gain
        psi = torch.cat([mem, psi_tok], dim=1)            # (B,K+N,d)

        # ---- 4. 骨干 ----
        if adaptive:
            logits, extra = self.backbone(psi, tau=tau, causal=causal,
                                          adaptive=True)
        elif return_stats:
            logits, extra = self.backbone(psi, tau=tau, causal=causal,
                                          return_stats=True)
        else:
            logits = self.backbone(psi, tau=tau, causal=causal)
            extra = {}

        # ---- 5. 语义直通偏置：保证 z 一定影响输出 ----
        # 只作用在主序列段（记忆位是内部对象，不该出现在词表上）
        if self.sem_bias_scale > 0:
            g = torch.sigmoid(self.mem_gate(z))                  # (B,1)
            bias = self.sem_bias(z)                               # (B,V)
            logits = logits.clone()
            logits[:, K:] = logits[:, K:] + \
                self.sem_bias_scale * g.unsqueeze(-1) * bias.unsqueeze(1)

        # ---- 6. EOS 抑制：正文前几步压 <eos>，治"抢跑" ----
        # ⚠️ logits 前 K 位是语义记忆位置，不属于正文，抑制只作用在主序列段。
        if self.eos_id is not None and self.p_id is not None:
            hit = (input_ids == self.p_id)
            if hit.any():
                p_start = torch.argmax(hit.int(), dim=1)
                pos = torch.arange(input_ids.shape[1], device=input_ids.device)
                near = ((pos[None, :] - p_start[:, None]) >= 0) & \
                       ((pos[None, :] - p_start[:, None]) < self.eos_suppress_steps)
                near = near & attention_mask.bool()          # (B, N)
                # 前面补 K 个 False（记忆位置不参与正文 EOS 抑制）
                near_full = torch.cat([
                    torch.zeros(B, K, device=near.device, dtype=near.dtype),
                    near], dim=1)                    # (B, K+N)
                pen = torch.zeros_like(logits)               # (B, K+N, V)
                pen[:, K:, self.eos_id] = -self.eos_penalty  # 只改主序列段
                logits = logits + pen * near_full.unsqueeze(-1).to(logits.dtype)

        if return_stats or adaptive:
            extra["z"] = z
            extra["mem_gate"] = torch.sigmoid(self.mem_gate(z))
            return logits, extra
        return logits

    def num_params(self):
        return sum(p.numel() for p in self.parameters())


# ======================================================================
# 权重迁移：V6r 的独立层 → Loop 的 pre/loop/post
# ======================================================================
def migrate_from_pnn(model: LoopPNNV7, pnn_state: dict, cfg: LoopPNNConfig,
                     verbose=True):
    """把普通 PNN 的层权重搬到 Loop 结构。

    策略：V6r 有 n_layers 个独立 PNNLayer。Loop 结构是
        pre(n_pre) + 共享块(1) + post(n_post)
    映射：前 n_pre 个 → pre；第 n_pre 个 → 共享 loop 块；
          其余 → post。embed/head/probe 直接搬。
    这样能继承 V6r 已训好的中文诗词建模能力。
    """
    bb = model.backbone
    new = {}
    for k, v in pnn_state.items():
        if k.startswith("layers."):
            continue
        if k.startswith("embed.") or k.startswith("head.") or \
           k.startswith("probe.") or k.startswith("tf."):
            new[k] = v

    n_old = 0
    for k in pnn_state:
        if k.startswith("layers."):
            n_old = max(n_old, int(k.split(".")[1]) + 1)
    n_loaded = 0
    if verbose:
        print(f"  旧层数 {n_old} → pre{cfg.n_pre} + loop×1 + post{cfg.n_post}")

    old_layers = []
    for i in range(n_old):
        pref = f"layers.{i}."
        old_layers.append({k[len(pref):]: v for k, v in pnn_state.items()
                           if k.startswith(pref)})

    n_need = cfg.n_pre + 1 + cfg.n_post
    if n_old < n_need:
        if verbose:
            print(f"  ⚠️ 旧层 {n_old} < 需 {n_need}，缺的部分随机初始化")
        while len(old_layers) < n_need:
            old_layers.append(None)

    for i, layer in enumerate(bb.pre):
        if old_layers[i] is not None:
            layer.load_state_dict(old_layers[i])
            n_loaded += 1
    if old_layers[cfg.n_pre] is not None:
        bb.loop.load_state_dict(old_layers[cfg.n_pre])
        n_loaded += 1
    for i, layer in enumerate(bb.post):
        src = old_layers[cfg.n_pre + 1 + i]
        if src is not None:
            layer.load_state_dict(src)
            n_loaded += 1

    # embed/head/probe/tf：键名一致，直接搬
    # state_dict 键是 backbone.embed.* 等，而 pnn_state 里是 embed.*，加前缀。
    new = {f"backbone.{k}": v for k, v in new.items()}
    missing, unexpected = model.load_state_dict(new, strict=False)
    # 迁移的层已单独载入，这些 missing 是误报；真正该报告的是
    # memory./mem_gate.（新增模块，本来就该 missing）
    real_missing = [m for m in missing if not m.startswith("memory.")
                    and not m.startswith("mem_gate.")]
    if verbose:
        print(f"  层迁移 {n_loaded}/{cfg.n_pre+1+cfg.n_post} 个 | "
              f"embed/head/probe 载入 {len(new)} 项")
        print(f"  未载入（应仅新增模块）：{len(real_missing)} 项 "
              f"{real_missing[:4] if real_missing else ''}")
        if unexpected:
            print(f"  ⚠️ unexpected: {unexpected[:8]}")
    return model


# ======================================================================
# 构建 / 加载
# ======================================================================
def build_v7(cfg=None, device="cuda"):
    cfg = cfg or LoopPNNConfig()
    model = LoopPNNV7(cfg)
    return model.to(device), cfg


def load_v7(pnn_ckpt=None, cfg_over=None, device="cuda"):
    cfg = LoopPNNConfig()
    if cfg_over:
        cfg = LoopPNNConfig(**{**cfg.to_dict(), **cfg_over})
    model, cfg = build_v7(cfg, device)
    if pnn_ckpt and os.path.exists(pnn_ckpt):
        ck = torch.load(pnn_ckpt, map_location="cpu", weights_only=False)
        print(f"[V7] 从 {pnn_ckpt} 迁移权重")
        migrate_from_pnn(model, ck["model"], cfg)
    else:
        print("[V7] 随机初始化（未提供 PNN ckpt）")
    return model, cfg


if __name__ == "__main__":
    torch.manual_seed(0)
    cfg = LoopPNNConfig()
    model, cfg = build_v7(cfg)
    print(f"总参数 {model.num_params():,}")
    print(f"  骨干 {sum(p.numel() for p in model.backbone.parameters()):,}")
    print(f"  语义接口 {sum(p.numel() for p in model.memory.parameters()):,}")
    x = torch.randint(1, 8016, (2, 40)).cuda()
    z = torch.randn(2, 384).cuda()
    lg = model(x, z)
    print("logits", tuple(lg.shape))
    lg2, ex = model(x, z, adaptive=True)
    print("adaptive: 实际圈数", ex["n_loops_used"], "序参量",
          [round(float(v), 4) for v in ex["r"][0]])

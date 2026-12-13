# -*- coding: utf-8 -*-
"""
PNN 核心 —— 严格按《物理化神经网络 PNN 架构白皮书》V1+V2 搭建。

范式：物理本体（Physics-as-Ontology）。forward = 场方程的离散演化，
      不是"用物理正则化神经网络"。物理规律就是 forward 函数本身。

七算子 + 四重注意力（§3.3）：
  ã_ij = softmax_j(β·⟨q_i,k_j⟩/√d)  ①相干/相位对齐
         · K_ij^λ                     ②共振/频率匹配（洛伦兹交叉核）
         · Θ_τ(T_i−T_j)               ③因果/推迟格林函数（软，可微）
         · e^{−iωR_ij/c}              ④推迟相位/时间场（酉，无损有序）

八级流水线（§8.1）：
  (1) 时间场  Ψ ← Ψ⊙E(T)
  (2a) 频率预测 ω0 = ω_min·exp(σ(sᵨᵀx))   —— 内容→谱指纹
  (2b) 极化  Q,K,V = ΨW_Q,ΨW_K,ΨW_V
  (2c) 相干核 Φ = −QK†/√d
  (2d) 玻尔兹曼 A = softmax(βΦ)
  (2e) 共振核 K_ij（洛伦兹交叉）
  (2f) 因果核 Θ_τ = σ((T_i−T_j)/τ)
  (2g) 推迟相位 P = e^{−iωR/c}
  (3) 驻波叠加 Ψ ← (A⊙K^λ⊙Θ⊙P)V
  (4) 共振+残差 Ψ ← Ψ + g(Ψ;ω0,γ)
  (5) 能量归一 Ψ ← Ψ/√⟨Ψ,Ψ⟩

复数用实双通道（§9.1）：ψ=a+ib∈C^{d/2} 存为 x∈R^d，前 d/2 实部、后 d/2 虚部。
三硬约束（§13）：γ 多尺度初始化；残差必留；γ>0 恒成立。
五个数稳定性（§9.3）：共振爆幅(γ下界+能量归一)、相位缠绕(多频带)、
      softmax饱和(β∈[0.1,10])、能量坍缩(残差+归一)、因果退火失控(指数退火+τ下界)。
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint


# ============================================================================
# 复数工具：实双通道（白皮书 §9.1）
# 约定：复向量 u∈C^{m} 存为实张量 x∈R^{2m}，[..., :m]=Re, [..., m:]=Im
# ============================================================================
def c_mul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """复数逐点乘：a,b 末维为 [Re|Im] 拼接（各 m 维）→ 同形。"""
    m = a.shape[-1] // 2
    ar, ai = a[..., :m], a[..., m:]
    br, bi = b[..., :m], b[..., m:]
    return torch.cat([ar * br - ai * bi, ar * bi + ai * br], dim=-1)


def c_abs_sq(x: torch.Tensor) -> torch.Tensor:
    """|<x,x>| = Σ|u|² = Σ(Re²+Im²)。"""
    m = x.shape[-1] // 2
    return (x[..., :m] ** 2 + x[..., m:] ** 2).sum(-1)


def energy_norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """(5) 能量归一：Ψ ← Ψ·√(m)/√mean(‖Ψ‖²)，保持每振子平均能量恒定。"""
    m = x.shape[-1] // 2
    s = c_abs_sq(x).unsqueeze(-1) + eps            # (...,N,1) 每位置能量
    scale = (math.sqrt(m) * s.rsqrt()).clamp(min=0.1, max=10.0)
    # 实部虚部同尺度缩放 = 复数整体缩放
    return x * scale


def wrap_phase(theta: torch.Tensor) -> torch.Tensor:
    """相位 mod 2π（防缠绕，§9.3 坑2）。"""
    return (theta + math.pi) % (2 * math.pi) - math.pi


def causal_prefix_mean(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """因果前缀均值：out[...,i] = mean(x[...,0:i+1])。
    ⚠️ 绝不能用 x.mean(-1) 做逐位置归一——那是跨位置归约，
       会让位置 i 的输出依赖 j>i（非因果泄漏，teacher-forcing 虚低、
       自回归崩溃）。所有沿 N 维的统计量都必须走前缀形式。"""
    csum = torch.cumsum(x, dim=-1)
    cnt = torch.arange(1, x.shape[-1] + 1, device=x.device, dtype=x.dtype)
    return csum / cnt.clamp(min=1) + eps


# ============================================================================
# (1) 时间场：位置 → 相位（酉旋转，§5）
#     E_ik = e^{iω_k T_i},  ω_k = ω_min·ρ^k,  ρ=(ω_max/ω_min)^{2/d}
# ============================================================================
class TimeField(nn.Module):
    def __init__(self, d_field: int, max_len: int = 512,
                 w_min: float = 1e-2, w_max: float = 1e2):
        super().__init__()
        self.m = d_field            # 复维度数 m；实张量宽 2m
        k = torch.arange(self.m).float()
        rho = (w_max / w_min) ** (2.0 / max(2 * self.m - 1, 1))
        omega = w_min * rho ** k    # (m,) 多频带
        self.register_buffer("omega", omega, persistent=False)
        self.register_buffer("T", torch.arange(max_len).float(), persistent=False)

    def forward(self, x: torch.Tensor, start: int = 0) -> torch.Tensor:
        """x: (B,N,2m) 实双通道 → 相位旋转后的 (B,N,2m)。"""
        N = x.shape[1]
        T = self.T[start:start + N].to(x.device)
        theta = torch.outer(T, self.omega.to(x.device))     # (N,m)
        cos, sin = theta.cos(), theta.sin()
        re, im = x[..., :self.m], x[..., self.m:]
        return torch.cat([re * cos - im * sin, re * sin + im * cos], dim=-1)


# ============================================================================
# (2a) 频率探针：内容 → 谱指纹（§3.1）
#      ω0_i = ω_min·exp(σ(sᵨᵀ x_i))，逐 token、逐头
# ============================================================================
class FrequencyProbe(nn.Module):
    def __init__(self, d_model: int, n_heads: int, w_min: float = 1e-2,
                 w_max: float = 1e2):
        super().__init__()
        # sᵨ: 每个头一个探针向量 → (B,N,H)
        self.s = nn.Parameter(torch.randn(d_model, n_heads) / math.sqrt(d_model))
        self.w_min, self.w_max = w_min, w_max
        self.log_span = math.log(w_max / w_min)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x(实特征): (B,N,d) → ω0: (B,N,H) ∈ [w_min,w_max]。"""
        u = torch.sigmoid(x @ self.s)
        return self.w_min * torch.exp(self.log_span * u)


# ============================================================================
# (2e) 共振核：洛伦兹交叉核（§3.2 定理 / A4）
#      K_ij = γ_i γ_j / ((ω0_i−ω0_j)² + ¼(γ_i+γ_j)²)，∈(0,1]
# ============================================================================
def lorentz_kernel(w0: torch.Tensor, gamma: torch.Tensor) -> torch.Tensor:
    """w0: (B,N,H) 逐token逐头固有频率; gamma: (H,) 每头线宽比例 ratio∈(0,1) → K:(B,H,N,N)。
       白皮书§9.2：γ_i = ratio_h·ω0_i（线宽正比于自身频率，多尺度 ratio 错开）。
       K_ij = γ_i γ_j / ((ω0_i−ω0_j)² + ¼(γ_i+γ_j)²)，K_ii=1，同频=1，失谐→0。"""
    wi = w0.unsqueeze(2)                       # (B,N,1,H)  ω0_i
    wj = w0.unsqueeze(1)                       # (B,1,N,H)  ω0_j
    ratio = gamma.view(1, 1, 1, -1).clamp(0.01, 0.5)   # (1,1,1,H) 多尺度线宽比
    gi, gj = ratio * wi, ratio * wj            # γ_i, γ_j 正比于各自频率
    num = gi * gj
    den = (wi - wj) ** 2 + 0.25 * (gi + gj) ** 2
    K = num / den.clamp(min=1e-8)              # (B,N,N,H)
    return K.permute(0, 3, 1, 2)               # (B,H,N,N)


# ============================================================================
# (2f) 因果核：软推迟格林函数（§6.7）
#      Θ_τ(t) = σ(t/τ)，τ→0 退化硬掩码；τ≥1/(2Δω)
# ============================================================================
def causal_kernel(T: torch.Tensor, tau: float) -> torch.Tensor:
    """T:(N,) 固有时 → Θ:(N,N)，Θ[i,j]=σ((T_i−T_j)/τ)。tau<=0 用硬掩码。"""
    diff = T.unsqueeze(-1) - T.unsqueeze(-2)         # (N,N)
    if tau <= 1e-6:
        return (diff >= 0).to(T.dtype)
    return torch.sigmoid(diff / tau)


# ============================================================================
# (2g) 推迟相位：时间场（§5，酉，模1）
#      P_ij = e^{−iω R_ij/c}，R_ij= c(T_i−T_j)（因果时）→ e^{−iω(T_i−T_j)}
# ============================================================================
def retarded_phase(T: torch.Tensor, omega: torch.Tensor, c: float = 1.0):
    """T:(N,), omega:(H,) → P:(H,N,N,2) 实双通道 [cosθ | −sinθ]。"""
    R = (T.unsqueeze(-1) - T.unsqueeze(-2)).clamp(min=0.0) / c   # (N,N)
    theta = R.unsqueeze(0) * omega.view(-1, 1, 1)                # (H,N,N)
    return torch.stack([theta.cos(), -theta.sin()], dim=-1)      # (H,N,N,2)


# ============================================================================
# (4) 共振非线性：洛伦兹响应（§7.1，唯一非线性，取代 GELU）
#     g(u;ω0,γ,ω) = u / √((ω0²−ω²)² + (γω)²)
# ============================================================================
def resonance_response(psi: torch.Tensor, w0: torch.Tensor, ratio: torch.Tensor,
                       heads_w0: torch.Tensor) -> torch.Tensor:
    """共振非线性（§7.1）：g(u;δ) = u/√(1+δ²)，δ=(ω0_i−ω_h)/(γ·ω_h)。
       psi:(B,N,2m); w0:(B,N,H) token固有频率; ratio:(H,) 线宽比γ/ω0;
       heads_w0:(H,) 每头驱动/固有频率。
       共振(δ≈0)→增益1；失谐→增益↓。这是唯一的非线性、梯度放大器(§7.2)。"""
    B, N, _ = psi.shape
    H = ratio.shape[0]
    wh = heads_w0.view(1, 1, H)
    r = ratio.view(1, 1, H).clamp(0.01, 0.5)
    # 无量纲失谐 δ = (ω0_i − ω_h) / (γ_h)  where γ_h = r_h·ω_h
    gamma_h = r * wh.clamp(min=1e-4)
    delta = (w0 - wh) / gamma_h.clamp(min=1e-6)          # (B,N,H)
    # 洛伦兹响应幅度 = 1/√(1+δ²) ∈ (0,1]
    resp = torch.rsqrt(1.0 + delta ** 2)                 # (B,N,H)
    # 多头均值 → 每位置标量增益，归一化到均值1防整体缩放
    gain = resp.mean(-1)                                  # (B,N)
    # ⚠️ 因果铁律：这里必须是前缀均值。原实现 gain.mean(-1) 是跨位置
    #    归约 → 位置 i 看见 j>i → teacher-forcing NLL 虚低、自回归生成崩溃。
    gain = gain / causal_prefix_mean(gain)
    gain = gain.clamp(min=0.5, max=2.0)
    return psi * gain.unsqueeze(-1)


# ============================================================================
# 单层：八级流水线（§8.1）
# ============================================================================
@dataclass
class PNNLayerConfig:
    n_heads: int = 4


class PNNLayer(nn.Module):
    def __init__(self, d_model: int, n_heads: int, c: float = 1.0, lam: float = 0.5):
        super().__init__()
        self.h = n_heads
        self.m = d_model // 2                 # 复维度
        self.dk = d_model // n_heads          # 每头实维
        assert self.dk % 2 == 0, "每头实维需为偶数（复双通道）"
        self.dkh = self.dk // 2
        # (2b) 极化率：W_Q 发射, W_K 接收, W_V 辐射, W_O 合成（器件参数）
        self.Wq = nn.Linear(d_model, d_model, bias=False)
        self.Wk = nn.Linear(d_model, d_model, bias=False)
        self.Wv = nn.Linear(d_model, d_model, bias=False)
        self.Wo = nn.Linear(d_model, d_model, bias=False)
        # (2d) 温度倒数 β，可学，clamp[0.1,10]
        self.beta = nn.Parameter(torch.tensor(1.0))
        # (2e)/(4) 每头固有频率 ω0、线宽比 ratio（多尺度）、驱动频率 ω
        base = torch.logspace(-2, 2, n_heads)
        self.heads_w0 = nn.Parameter(base.clone())                        # 头固有频率
        # γ_i = ratio_h·ω0_i：ratio∈[0.05,0.5] 多尺度错开（§9.2），
        # 保证"共振带宽=可学习带宽"，且不同头选择性不同
        self.gamma = nn.Parameter(torch.logspace(math.log10(0.05), math.log10(0.5), n_heads))
        self.omega = nn.Parameter(base.clone())                           # 驱动频率(推迟相位)
        self.lam = nn.Parameter(torch.tensor(lam))                        # 共振权重
        self.c = c

    def forward(self, psi, w0, T, tau, causal: bool = True):
        """
        psi: (B,N,d) 实双通道（d=2m）  w0: (B,N,H)  T:(N,)  tau:float
        返回: (B,N,d)
        """
        B, N, d = psi.shape
        x = psi

        # (2b) 极化
        q = self.Wq(x).view(B, N, self.h, self.dk)
        k = self.Wk(x).view(B, N, self.h, self.dk)
        v = self.Wv(x).view(B, N, self.h, self.dk)

        # (2c) 相干核 Φ = −⟨q,k⟩/√d_k  （相干度=相位差余弦）
        phi = -torch.einsum('bihd,bjhd->bhij', q, k) / math.sqrt(self.dk)

        # (2f) 因果核：推迟格林支集。⚠️ 必须并入 softmax 的对数里，
        #     不能先 softmax 再相乘——那样分母含未来位置 j>t，
        #     即使 Θ≈0 也会缩放 j<=t 的权重（非因果泄漏）。
        if causal:
            Theta = causal_kernel(T, tau).to(phi.dtype)[None, None]   # (1,1,N,N)
            log_theta = torch.log(Theta.clamp(min=1e-30))            # τ→0 ⇒ −∞ 支集
        else:
            log_theta = 0.0

        # (2d) 玻尔兹曼占据 A = softmax(βΦ + logΘ)  —— 因果在支集内归一
        beta = self.beta.clamp(0.1, 10.0)
        A = torch.softmax(beta * phi + log_theta, dim=-1)   # (B,H,N,N)

        # (2e) 共振核：频率匹配
        K = lorentz_kernel(w0, self.gamma)               # (B,H,N,N)

        # (2g) 推迟相位：酉，无损
        P = retarded_phase(T, self.omega, self.c)        # (H,N,N,2)

        # 合成全耦合：实包络 × 复相位（Θ 已在 A 中，不再重复相乘）
        lam = self.lam.clamp(0.0, 2.0)
        W = A * K.pow(lam)                                # (B,H,N,N)
        # 复乘：W(实) · P(复)。P 的实部=cos, 虚部=−sin
        Wr = W * P[..., 0][None, ...]                     # (B,H,N,N)
        Wi = W * P[..., 1][None, ...]

        # (3) 驻波叠加：(W ⊙ e^{iθ}) V，实双通道展开
        v_re, v_im = v[..., :self.dkh], v[..., self.dkh:]
        out_r = torch.einsum('bhij,bjhd->bihd', Wr, v_re) - torch.einsum('bhij,bjhd->bihd', Wi, v_im)
        out_i = torch.einsum('bhij,bjhd->bihd', Wr, v_im) + torch.einsum('bhij,bjhd->bihd', Wi, v_re)
        out = torch.cat([out_r, out_i], dim=-1).reshape(B, N, d)   # (B,N,d)
        out = self.Wo(out)                                 # (6) 输出投影(极化合成)

        # (4) 共振 + 残差：Ψ ← Ψ + g(Ψ)；残差是压缩映射下能量守恒的必要条件(§7.5)
        out = out + psi
        out = resonance_response(out, w0, self.gamma, self.heads_w0)

        # (5) 能量归一（等能面）
        # 数值夹具（§9.3 坑1）：共振爆幅时 tanh 类饱和可能溢出，
        # nan_to_num 防止 NaN/Inf 流入下一层 GEMM（否则 cuBLAS 崩）。
        out = torch.nan_to_num(out, nan=0.0, posinf=1e3, neginf=-1e3)
        return energy_norm(out)

    def clip_physics(self):
        """§9.4 物理量裁剪：γ/ω0 比∈[0.01,0.5]；β[0.1,10]；ω0,ω>0。
           γ>0 恒成立（否则时间箭头消失，因果失效）。"""
        with torch.no_grad():
            self.gamma.clamp_(0.01, 0.5)          # ratio 下界=时间箭头不灭
            self.beta.clamp_(0.1, 10.0)
            self.heads_w0.clamp_(min=1e-4)
            self.omega.clamp_(min=1e-4)


# ============================================================================
# 整网（§8.2）：token → 复振子初态 → L×(八级流水线) → 读出 → logits
# ============================================================================
@dataclass
class PNNConfig:
    vocab_size: int = 8014
    max_seq_len: int = 128
    d_model: int = 384                  # 实双通道宽度，复维度 m=d_model/2
    n_layers: int = 6
    n_heads: int = 6
    c: float = 1.0
    lam: float = 0.5
    tau0: float = 1.0                   # 因果锐度初值（软）
    tau_min: float = 1e-2               # 评测/后期硬因果
    tau_decay_frac: float = 0.3         # τ 指数退火时间常数比例
    w_min: float = 1e-2
    w_max: float = 1e2
    pad_id: int = 0
    use_ckpt: bool = False
    seed: int = 1234
    # 诊断
    track_health: bool = True


class PNNModel(nn.Module):
    """严格按白皮书的 PNN 语言模型，可直接接 data.py 的 batch。"""

    def __init__(self, cfg: PNNConfig):
        super().__init__()
        self.cfg = cfg
        self.m = cfg.d_model // 2

        # [0] 输入层：token → 复振幅初态（幅值+相位）。
        # 白皮书 §2 载体是复振幅；这里 embedding 输出当作 (Re,Im) 双通道，
        # 再用能量归一固定初态能量，保证 φ 与 a 都有意义。
        self.embed = nn.Embedding(cfg.vocab_size, cfg.d_model)
        nn.init.normal_(self.embed.weight, std=1.0 / math.sqrt(cfg.d_model))

        self.tf = TimeField(self.m, cfg.max_seq_len, cfg.w_min, cfg.w_max)
        self.probe = FrequencyProbe(cfg.d_model, cfg.n_heads, cfg.w_min, cfg.w_max)
        self.layers = nn.ModuleList([
            PNNLayer(cfg.d_model, cfg.n_heads, cfg.c, cfg.lam)
            for _ in range(cfg.n_layers)
        ])
        self.norm_f = energy_norm

        # [2] 输出层：极化合成到词表
        self.head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        nn.init.normal_(self.head.weight, std=1.0 / math.sqrt(cfg.d_model))

        # 观测用的 τ（外部训练循环注入）
        self.tau = cfg.tau0
        self._last_health = {}

    def set_tau(self, tau: float):
        self.tau = float(tau)

    def forward(self, input_ids, attention_mask=None, return_stats=False,
                tau=None, causal=True, return_hidden=False):
        """
        input_ids: (B,N)
        返回 logits: (B,N,V)
        return_hidden=True 时额外返回最终 psi: (B,N,d)（供段级语义表征池化）。
        默认调用完全不变，动力学/因果路径未改动。
        """
        cfg = self.cfg
        B, N = input_ids.shape
        if attention_mask is None:
            attention_mask = (input_ids != cfg.pad_id).float()

        # [0] token → 复振子初态：embedding 的实双通道，能量归一
        psi = self.embed(input_ids)                          # (B,N,d)
        psi = energy_norm(psi)                                # 固定初态能量

        # 内容 → 谱指纹 ω0（每个 token 每头一个固有频率）
        # 用 psi 的实部能量当"内容强度"喂给探针
        content = torch.cat([psi[..., :self.m], psi[..., self.m:]], dim=-1)
        w0 = self.probe(content)                              # (B,N,H)

        # [1] 时间场：位置 → 相位（酉）
        psi = self.tf(psi)                                    # (B,N,d)

        T = torch.arange(N, device=input_ids.device, dtype=psi.dtype)
        tau_now = self.tau if tau is None else tau

        stats = []
        for layer in self.layers:
            if cfg.use_ckpt and self.training:
                psi = torch.utils.checkpoint.checkpoint(
                    layer, psi, w0, T, tau_now, causal, use_reentrant=False)
            else:
                psi = layer(psi, w0, T, tau_now, causal)
            if return_stats:
                with torch.no_grad():
                    stats.append({
                        "energy": float(c_abs_sq(psi).mean()),
                        "beta": float(layer.beta.clamp(0.1, 10.0).item()),
                        "gamma_min": float(layer.gamma.min().item()),
                        "gain": float(layer.lam.item()),
                    })

        psi = self.norm_f(psi)
        logits = self.head(psi)                               # (B,N,V)

        if return_stats and return_hidden:
            return logits, {"stats": stats, "tau": tau_now, "omega0": w0,
                            "hidden": psi}
        if return_stats:
            return logits, {"stats": stats, "tau": tau_now, "omega0": w0}
        if return_hidden:
            return logits, psi
        return logits

    def clip_physics(self):
        for layer in self.layers:
            layer.clip_physics()

    @torch.no_grad()
    def generate(self, idx, max_new_tokens=64, temperature=0.9, top_k=50,
                 top_p=0.9, repetition_penalty=1.1, eos_id=2, tau=None):
        self.eval()
        tau_use = self.cfg.tau_min if tau is None else tau
        for _ in range(max_new_tokens):
            lg = self(idx, tau=tau_use)[:, -1, :].float() / max(temperature, 1e-6)
            if repetition_penalty != 1.0:
                for b in range(idx.shape[0]):
                    uniq = torch.unique(idx[b])
                    lg[b, uniq] = torch.where(lg[b, uniq] < 0,
                                              lg[b, uniq] * repetition_penalty,
                                              lg[b, uniq] / repetition_penalty)
            v, _ = torch.topk(lg, min(top_k, lg.shape[-1]))
            lg[lg < v[:, [-1]]] = -float("inf")
            probs = F.softmax(lg, dim=-1)
            ss, si = torch.sort(probs, descending=True, dim=-1)
            cum = ss.cumsum(-1)
            ss[cum - ss > top_p] = 0.0
            ss = ss / ss.sum(-1, keepdim=True)
            nxt = si.gather(-1, torch.multinomial(ss, 1))
            idx = torch.cat([idx, nxt], dim=1)
            if idx.shape[0] == 1 and int(nxt[0, 0]) == eos_id:
                break
        return idx

    def num_params(self):
        return sum(p.numel() for p in self.parameters())


def build_pnn(V=8014, **overrides):
    cfg = PNNConfig(vocab_size=V, **overrides)
    return PNNModel(cfg), cfg


if __name__ == "__main__":
    torch.manual_seed(0)
    model, cfg = build_pnn(V=8014, d_model=384, n_layers=6, n_heads=6)
    print(f"params = {model.num_params():,}")
    idx = torch.randint(0, 8014, (2, 64))
    out, st = model(idx, return_stats=True)
    print("logits:", out.shape, "layers:", len(st["stats"]))
    print("tau:", st["tau"])
    print("OK")

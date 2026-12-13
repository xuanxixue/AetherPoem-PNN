# -*- coding: utf-8 -*-
"""AetherPoem V7.1：Loop PNN 标签条件语言模型（离散组合标签）。

═══════════════════════════════════════════════════════════════════════
为什么改成离散标签条件（而非连续向量 z）
═══════════════════════════════════════════════════════════════════════
之前的 V7 用 e5 的连续向量 z 注入，实测语义 gap 恒≈0 —— z 是外挂浮点
向量，PNN 读不进去。改用**离散组合标签**（100 个、每首 1~N 个）后，
标签就是普通 token，直接拼接在序列前缀，走 embedding + Loop PNN 物理层，
是模型天然能读的强条件，不需要任何特殊注入机制。

架构 = Loop PNN 骨干 + 标准自回归 LM。
  序列：[<d> 標籤1、標籤2… <e> <t> 标题 <p> 正文 <eos>]
  标签是「条件前缀」，生成时先把标签生成完，再自回归生成标题、正文。

与 LoopPNNV7（z 版）的差别：删掉 SemanticMemory / sem_bias / mem_gate，
只剩 embed → energy_norm → LoopPNNBackbone → head。更干净、参数更少。
"""
from __future__ import annotations

import json
import math
import os
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from .pnn_core import energy_norm, c_abs_sq
from .pnn_v7 import LoopPNNBackbone, LoopPNNConfig, migrate_from_pnn

ROOT = str(__import__("pathlib").Path(__file__).resolve().parent.parent)


class LoopPNNLM(nn.Module):
    """Loop PNN 标签条件语言模型。

    forward(input_ids) → logits (B,N,V)
    输入序列就是完整因果序列 [<d>标签<e><t>标题<p>正文<eos>]，
    没有任何旁路注入 —— 标签是序列的一部分，天然被建模。
    """

    def __init__(self, cfg: LoopPNNConfig):
        super().__init__()
        self.cfg = cfg
        self.backbone = LoopPNNBackbone(cfg)
        self.eos_id = None
        self.p_id = None
        self.eos_suppress_steps = 8
        self.eos_penalty = 8.0

    def set_tau(self, tau):
        self.backbone.set_tau(tau)

    def clip_physics(self):
        self.backbone.clip_physics()

    def forward(self, input_ids, attention_mask=None, tau=None, causal=True,
                return_stats=False, adaptive=False):
        cfg = self.cfg
        B, N = input_ids.shape
        if attention_mask is None:
            attention_mask = (input_ids != cfg.pad_id).float()

        # token → 复振子初态
        psi = self.backbone.embed(input_ids)
        psi = energy_norm(psi)

        # 骨干
        if adaptive:
            logits, extra = self.backbone(psi, tau=tau, causal=causal,
                                          adaptive=True)
        elif return_stats:
            logits, extra = self.backbone(psi, tau=tau, causal=causal,
                                          return_stats=True)
        else:
            logits = self.backbone(psi, tau=tau, causal=causal)
            extra = {}

        # EOS 抑制：正文前几步压 <eos>，治"抢跑"（只作用在正文段）
        if self.eos_id is not None and self.p_id is not None:
            hit = (input_ids == self.p_id)
            if hit.any():
                p_start = torch.argmax(hit.int(), dim=1)
                pos = torch.arange(N, device=input_ids.device)
                near = ((pos[None, :] - p_start[:, None]) >= 0) & \
                       ((pos[None, :] - p_start[:, None]) < self.eos_suppress_steps)
                near = near & attention_mask.bool()
                if near.any():
                    pen = torch.zeros_like(logits)
                    pen[..., self.eos_id] = -self.eos_penalty
                    logits = logits + pen * near.unsqueeze(-1).to(logits.dtype)

        if return_stats or adaptive:
            return logits, extra
        return logits

    def num_params(self):
        return sum(p.numel() for p in self.parameters())


def load_lm(ckpt=None, cfg_over=None, device="cuda"):
    cfg = LoopPNNConfig()
    if cfg_over:
        cfg = LoopPNNConfig(**{**cfg.to_dict(), **cfg_over})
    model = LoopPNNLM(cfg).to(device)
    if ckpt and os.path.exists(ckpt):
        ck = torch.load(ckpt, map_location="cpu", weights_only=False)
        print(f"[V7.1] 从 {ckpt} 迁移权重")
        migrate_from_pnn(model, ck.get("model", ck), cfg)
    else:
        print("[V7.1] 随机初始化（未提供 PNN ckpt）")
    return model, cfg


if __name__ == "__main__":
    torch.manual_seed(0)
    model, cfg = load_lm(cfg_over={"n_loops": 4, "n_memory": 4})
    print(f"参数 {model.num_params():,}")
    x = torch.randint(1, 8016, (2, 40)).cuda()
    lg = model(x)
    print("logits", tuple(lg.shape))
    lg2, ex = model(x, adaptive=True)
    print("adaptive 实际圈数", ex["n_loops_used"], "r", 
          [round(float(v), 4) for v in ex["r"][0]])
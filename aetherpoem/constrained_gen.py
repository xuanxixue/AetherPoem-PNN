# -*- coding: utf-8 -*-
"""格律约束解码器：在 PNN 采样时按平仄/押韵屏蔽候选字

核心思路
--------
标准 beam 会自由生成，这里改成「受约束的逐字采样」：
  1. 先按选定格律谱（如五绝·仄起）确定每一句的 平/仄 模板 + 押韵位；
  2. 生成句内每个字时，把不符合该位置平仄的 token 的 logit 设为 -inf；
  3. 押韵句末字，再限制到参照韵部（首句入韵则用首句韵，否则用第2句韵）；
  4. 「一三五不论，二四六分明」：只约束关键位 + 句末，其余位置自由，
     避免约束过强把语义挤没；
  5. 严格度 strength∈[0,1]：1.0 硬屏蔽，<1 时软惩罚（logit 减 penalty），
     留出与语义折中的余地。

不修改模型权重，纯推理期 logit 偏置。
"""
from __future__ import annotations

import math

import numpy as np
import torch

from .prosody import Prosody, PATTERNS, _LINE_LEN, PING, ZE, NON_HAN


def build_mask(prosody: Prosody, want_tone: int, rhyme_ref: str = "",
               allow_rhyme: bool = False, strength: float = 1.0,
               device="cuda", rhyme_hard: bool = True):
    """返回形状 (V,) 的 logit 偏置：不合平仄/韵的字为 -inf 或大负数。

    rhyme_hard=True 时押韵位**硬屏蔽**（韵部外的字直接 -inf）：
    押韵是格律硬要求，而平仄可用「一三五不论」容错；两者若用同一软强度，
    韵部惩罚（-4×strength）压不过 logits 尺度，实测押韵率只有 33%。
    """
    V = prosody.V
    bias = torch.zeros(V, device=device)
    allowed = torch.as_tensor(prosody._by_tone[want_tone], device=device)
    if strength >= 0.999:
        bias.fill_(-float("inf"))
        bias[allowed] = 0.0
    else:
        bias[allowed] = 0.0
        others = torch.ones(V, dtype=torch.bool, device=device)
        others[allowed] = False
        bias[others] = -6.0 * strength
    if allow_rhyme and rhyme_ref:
        rids = prosody._by_rhyme.get(rhyme_ref, [])
        if len(rids) > 0:
            rids = torch.as_tensor(rids, device=device)
            if rhyme_hard:
                # 硬屏蔽：只留韵部内的字（再与平仄取交集）
                keep = torch.zeros(V, dtype=torch.bool, device=device)
                keep[rids] = True
                bias[~keep] = -float("inf")
                # 若韵部内没有满足平仄的字，放宽平仄（保押韵优先）
                both = keep & torch.isin(
                    torch.arange(V, device=device), allowed)
                if both.any():
                    bias = torch.where(both, torch.zeros_like(bias), bias)
                else:
                    bias = torch.where(keep, torch.zeros_like(bias), bias)
            else:
                bias = bias.clone()
                mask_r = torch.ones(V, dtype=torch.bool, device=device)
                mask_r[rids] = False
                bias[mask_r] -= 12.0 * strength
    return bias


@torch.no_grad()
def generate_poem(model, prosody, seed, meter="五绝", pattern_idx=0,
                  max_new=64, temperature=0.9, top_k=24, strength=0.85,
                  repetition_penalty=1.15, eos_id=2, stoi=None, itos=None):
    """按格律谱逐字生成一首诗。

    seed: (1, L) 的 prompt token（<d>意图<e><t>标题<p>）
    返回: (token_id列表, 元信息 dict)  —— 只含正文，不含 seed
    """
    pat, rhyme_flags = PATTERNS[meter][pattern_idx % len(PATTERNS[meter])]
    L = _LINE_LEN[meter]
    n_lines = len(pat)
    bad_ids = []
    if stoi is not None:
        for c in ("<pad>", "<unk>", "<eos>", "<d>", "<e>", "<t>", "<p>",
                  "，", "。", "！", "？", "；", "、", "：", "·"):
            if c in stoi:
                bad_ids.append(stoi[c])
    idx = seed.clone()
    start = idx.shape[1]
    rhyme_ref = ""
    body = []
    meta = {"meter": meter, "pattern": pattern_idx, "rhyme": ""}

    for li in range(n_lines):
        line = []
        for pos in range(L):
            want = pat[li][pos]
            at_end = (pos == L - 1)
            allow_r = at_end and rhyme_flags[li]
            bias = build_mask(prosody, want, rhyme_ref, allow_r, strength,
                              device=idx.device)
            lg = model(idx, tau=0.01)[:, -1, :].float() / max(temperature, 1e-6)
            lg = lg + bias
            if bad_ids:
                lg[0, bad_ids] = -float("inf")
            if repetition_penalty > 1.0 and body:
                uniq = torch.unique(torch.tensor(body, device=idx.device))
                lg[0, uniq] = torch.where(lg[0, uniq] < 0,
                                          lg[0, uniq] * repetition_penalty,
                                          lg[0, uniq] / repetition_penalty)
            v, _ = torch.topk(lg, min(top_k, lg.shape[-1]))
            lg[lg < v[:, [-1]]] = -float("inf")
            p = torch.softmax(lg, -1)
            if not torch.isfinite(p).all() or p.sum() < 0.5:
                nxt = torch.tensor([[int(prosody._by_tone[want][0])]], device=idx.device)
            else:
                nxt = torch.multinomial(p, 1)
            tid = int(nxt[0, 0])
            line.append(tid)
            body.append(tid)
            idx = torch.cat([idx, nxt], 1)
            # 首句入韵 / 第2句末：确立参照韵
            if at_end and allow_r and not rhyme_ref:
                rhyme_ref = prosody.rhyme[tid] if tid < prosody.V else ""
                meta["rhyme"] = rhyme_ref
            if idx.shape[1] - start >= max_new:
                meta["truncated"] = True
                return body, meta
        # 句末标点：非末句「，」，末句「。」
        if li < n_lines - 1 and stoi is not None and "，" in stoi:
            comma_id = stoi["，"]
            comma = torch.tensor([[comma_id]], device=idx.device)
            idx = torch.cat([idx, comma], 1)
            body.append(comma_id)
        elif stoi is not None and "。" in stoi:
            dot_id = stoi["。"]
            dot = torch.tensor([[dot_id]], device=idx.device)
            idx = torch.cat([idx, dot], 1)
            body.append(dot_id)
    return body, meta

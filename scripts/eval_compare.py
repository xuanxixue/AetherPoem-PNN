# -*- coding: utf-8 -*-
"""AetherFold 对比实验 · 共用评测器

对 V7.1 与 AetherFold-v0.3 用**完全相同的序列、切分、种子**测：
  1. token NLL（teacher forcing）
  2. 标签 gap（正确标签前缀 vs 打乱标签前缀的 NLL 差）
  3. 因果性（扰动位置 i 的 token，检查 i 之前 logits 是否严格不变）
  4. 参数量 / 推理延迟

所有模型必须实现同一接口：
    model(input_ids, tau=..., causal=...) -> logits [B,N,V])
"""
import json
import os
import sys
import time

import torch
import torch.nn.functional as F

STUDIO = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, STUDIO)

VOCAB = json.load(open(os.path.join(STUDIO, "weights", "vocab.json"), encoding="utf-8"))
ITOS = VOCAB["itos"]
STOI = {c: i for i, c in enumerate(ITOS)}

# 固定样本集：覆盖 五绝/七绝/五律/七律 各若干，标签来自真实 poem_labels
PROBES = [
    ("梅花", ["牆角數枝梅", "凌寒獨自開", "遙知不是雪", "為有暗香來"], ["梅花", "高潔"]),
    ("靜夜思", ["床前明月光", "疑是地上霜", "舉頭望明月", "低頭思故鄉"], ["明月", "思念"]),
    ("春曉", ["春眠不覺曉", "處處聞啼鳥", "夜來風雨聲", "花落知多少"], ["早春", "寫景"]),
    ("登高", ["風急天高猿嘯哀", "渚清沙白鳥飛回", "無邊落木蕭蕭下", "不盡長江滾滾來"], ["秋", "壯志"]),
    ("山居秋暝", ["空山新雨後", "天氣晚來秋", "明月松間照", "清泉石上流"], ["山水", "清幽"]),
    ("江雪", ["千山鳥飛絕", "萬徑人蹤滅", "孤舟蓑笠翁", "獨釣寒江雪"], ["孤舟", "孤獨"]),
]


def build_seq(title, lines, labels, stoi=STOI):
    """完全复刻 app.Engine.tag_prefix 的序列格式。"""
    D, E, T, P, EOS = (stoi[k] for k in ("<d>", "<e>", "<t>", "<p>", "<eos>"))
    seq = [D]
    for i, lab in enumerate(labels):
        if i:
            seq.append(stoi.get("、", 1))
        seq += [stoi.get(c, 1) for c in lab]
    seq += [E, T]
    seq += [stoi.get(c, 1) for c in title]
    seq += [P]
    seq += [stoi.get(c, 1) for ln in lines for c in ln]
    seq += [EOS]
    return seq


def pad_batch(seqs, pad_id=0):
    n = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), n), pad_id, dtype=torch.long)
    mask = torch.zeros(len(seqs), n)
    for i, s in enumerate(seqs):
        ids[i, : len(s)] = torch.tensor(s, dtype=torch.long)
        mask[i, : len(s)] = 1.0
    return ids, mask


@torch.no_grad()
def nll(model, seqs, device="cpu", tau=0.1):
    ids, mask = pad_batch(seqs)
    ids, mask = ids.to(device), mask.to(device)
    model.eval()
    logits = model(ids, attention_mask=mask, tau=tau, causal=True)
    if isinstance(logits, tuple):
        logits = logits[0]
    lp = F.log_softmax(logits.float(), dim=-1)
    tgt = ids[:, 1:]
    pick = lp[:, :-1].gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
    return -(pick * mask[:, 1:]).sum() / mask[:, 1:].sum()


@torch.no_grad()
def label_gap(model, device="cpu", tau=0.1):
    """正确标签 vs 打乱标签的 NLL 差 —— 检测标签条件是否真被读取。"""
    real, shuffled = [], []
    for title, lines, labels in PROBES:
        real.append(build_seq(title, lines, labels))
        shuffled.append(build_seq(title, lines, labels[::-1]))
    return (nll(model, shuffled, device, tau) - nll(model, real, device, tau)).item()


@torch.no_grad()
def causality_check(model, device="cpu", tau=0.1):
    """扰动位置 i 的 token，检查 i 之前 logits 是否严格不变。"""
    seq = build_seq(*PROBES[0])
    ids = torch.tensor([seq], device=device)
    logits0 = model(ids, tau=tau, causal=True)
    if isinstance(logits0, tuple):
        logits0 = logits0[0]
    # 扰动正文中间某位置
    i = len(seq) // 2
    ids2 = ids.clone()
    ids2[0, i] = (ids2[0, i] + 17) % len(ITOS)
    logits1 = model(ids2, tau=tau, causal=True)
    if isinstance(logits1, tuple):
        logits1 = logits1[0]
    diff = (logits0[0, :i] - logits1[0, :i]).abs().max().item()
    return diff


@torch.no_grad()
def latency(model, device="cpu", tau=0.1, repeats=5):
    seq = build_seq(*PROBES[0])
    ids = torch.tensor([seq], device=device)
    model.eval()
    for _ in range(2):
        model(ids, tau=tau, causal=True)
    t0 = time.time()
    for _ in range(repeats):
        model(ids, tau=tau, causal=True)
    if device == "cuda":
        torch.cuda.synchronize()
    return (time.time() - t0) / repeats


def evaluate(model, name, device="cpu"):
    seqs = [build_seq(*p) for p in PROBES]
    row = {
        "model": name,
        "params": sum(p.numel() for p in model.parameters()),
        "nll": round(nll(model, seqs, device).item(), 6),
        "label_gap": round(label_gap(model, device), 6),
        "causality_max_diff": round(causality_check(model, device), 10),
        "latency_s": round(latency(model, device), 4),
    }
    return row


if __name__ == "__main__":
    from aetherpoem.loop_pnn_lm import LoopPNNLM
    from aetherpoem.pnn_v7 import LoopPNNConfig

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(4)
    ck = torch.load(os.path.join(STUDIO, "weights", "pnn_v71_best.pt"),
                    map_location="cpu", weights_only=False)
    cfg = LoopPNNConfig.from_dict(ck["cfg"])
    model = LoopPNNLM(cfg).to(dev)
    model.load_state_dict(ck["model"])
    print(json.dumps(evaluate(model, "Loop-PNN-V7.1", dev), ensure_ascii=False, indent=2))

# -*- coding: utf-8 -*-
"""AetherFold v0.4 消融实验：定位 loss 平台期的真正原因。

对比 4 组配置（各 3000 步，同数据/同种子/同优化器）：
  A  cross=False, r=32   ← v0.3 修复版（基场正交+probe接通），无跨位置耦合
  B  cross=True,  r=32   ← 只加跨位置耦合
  C  cross=False, r=128  ← 只放大基空间（验证 r 维瓶颈假设）
  D  cross=True,  r=128  ← 两者都做

判据：哪一组的 loss 明显低于 A，就说明瓶颈在该项。
"""
import json
import os
import random
import sys
import time

import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import eval_compare as ec
from aetherpoem.pnn_v7 import LoopPNNConfig
from aetherfold.model_v04 import FoldConfig, AetherFoldLM

SEED = 20261129
STEPS = 3000
BATCH = 8
HELD_OUT = 200
CACHE = os.path.join(HERE, "checkpoints", "seqs_cache.pkl")


def load_seqs():
    import pickle
    seqs = pickle.load(open(CACHE, "rb"))
    random.Random(SEED).shuffle(seqs)
    return seqs[:HELD_OUT], seqs[HELD_OUT:]


def make_batch(train_seqs, step):
    rnd = random.Random(SEED + step)
    idx = rnd.sample(range(len(train_seqs)), min(BATCH, len(train_seqs)))
    return [train_seqs[i] for i in idx]


def lr_at(step, total, warmup, lr):
    if step < warmup:
        return lr * (step + 1) / warmup
    prog = (step - warmup) / max(total - warmup, 1)
    return lr * 0.05 + 0.95 * lr * 0.5 * (1 + math.cos(math.pi * prog))


import math


def run(tag, cross, r, steps=STEPS, device="cuda"):
    torch.manual_seed(SEED)
    random.seed(SEED)
    ck = torch.load(os.path.join(HERE, "weights", "pnn_v71_best.pt"),
                    map_location="cpu", weights_only=False)
    base = LoopPNNConfig.from_dict(ck["cfg"])
    cfg = FoldConfig(base=base, K=16, r=r, n_loops=4, freeze_basis=True,
                     cross_couple=cross, n_heads=6)
    model = AetherFoldLM(cfg, init_from=None).to(device)
    n_all = sum(p.numel() for p in model.parameters())

    held, train_seqs = load_seqs()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                            lr=2e-4, weight_decay=0.01, betas=(0.9, 0.95))
    model.train()
    t0 = time.time()
    hist = []
    for step in range(steps):
        lr = lr_at(step, steps, 200, 2e-4)
        for g in opt.param_groups:
            g["lr"] = lr
        seqs = make_batch(train_seqs, step)
        ids, mask = ec.pad_batch(seqs)
        ids, mask = ids.to(device), mask.to(device)
        opt.zero_grad(set_to_none=True)
        logits = model(ids, attention_mask=mask, tau=0.1, causal=True)
        lp = F.log_softmax(logits.float(), -1)
        tgt = ids[:, 1:]
        loss = -(lp[:, :-1].gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
                 * mask[:, 1:]).sum() / mask[:, 1:].sum()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        model.clip_physics()
        if (step + 1) % 500 == 0:
            hist.append((step + 1, round(loss.item(), 4)))
            print(f"  [{tag}] step {step+1:5d}  loss {loss.item():.4f}  "
                  f"{time.time()-t0:.0f}s", flush=True)

    # held NLL
    model.eval()
    hs, hn = 0.0, 0
    with torch.no_grad():
        for i in range(0, len(held), 16):
            chunk = held[i:i + 16]
            ids, mask = ec.pad_batch(chunk)
            ids, mask = ids.to(device), mask.to(device)
            lg = model(ids, attention_mask=mask, tau=0.1, causal=True)
            lp = F.log_softmax(lg.float(), -1)
            pick = lp[:, :-1].gather(-1, ids[:, 1:].unsqueeze(-1)).squeeze(-1)
            hs += float(-(pick * mask[:, 1:]).sum())
            hn += int(mask[:, 1:].sum())
    held_nll = hs / max(hn, 1)
    res = {"tag": tag, "cross": cross, "r": r, "params": n_all,
           "final_loss": hist[-1][1], "held_nll": round(held_nll, 4),
           "hist": hist, "seconds": round(time.time() - t0)}
    print(f"[{tag}] FINAL loss={res['final_loss']}  held_nll={res['held_nll']}  "
          f"params={n_all:,}  {res['seconds']}s\n", flush=True)
    return res


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    configs = [
        ("A_noCross_r32", False, 32),
        ("B_cross_r32", True, 32),
        ("C_noCross_r128", False, 128),
        ("D_cross_r128", True, 128),
    ]
    results = []
    for tag, cross, r in configs:
        if which != "all" and which not in tag:
            continue
        results.append(run(tag, cross, r))
    print("=" * 72)
    print(f"{'配置':<20}{'参数量':>12}{'final loss':>14}{'held NLL':>12}")
    print("-" * 72)
    for res in results:
        print(f"{res['tag']:<20}{res['params']:>12,}{res['final_loss']:>14}{res['held_nll']:>12}")
    json.dump(results, open(os.path.join(HERE, "ablation_v04.json"), "w",
                            encoding="utf-8"), ensure_ascii=False, indent=1)
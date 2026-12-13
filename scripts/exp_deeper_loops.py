# -*- coding: utf-8 -*-
"""实验：加深 Fold-δ 循环深度（n_loops 4→8）能否提升 held NLL。

动机：诊断显示 train NLL 5.42 ≈ held NLL 5.50（几乎无过拟合），
说明瓶颈是表达力上限而非训练不足。折叠架构的核心优势是"加循环不加参数"，
因此加深循环是最便宜、最贴合架构假设的提升路径。

同条件：同语料 362,212 条 / 同 held 200 / 同 seed / 同优化器 / 各 3000 步。
权重独立保存，不覆盖 aetherfold_v05_best.pt。
"""
import argparse
import math
import os
import pickle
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
BATCH = 8
CACHE = os.path.join(HERE, "checkpoints", "seqs_cache.pkl")


def load_seqs():
    seqs = pickle.load(open(CACHE, "rb"))
    random.Random(SEED).shuffle(seqs)
    return seqs[:200], seqs[200:]


def make_batch(train, step):
    rnd = random.Random(SEED + step)
    idx = rnd.sample(range(len(train)), min(BATCH, len(train)))
    return [train[i] for i in idx]


def lr_at(step, total, warmup, lr):
    if step < warmup:
        return lr * (step + 1) / warmup
    prog = (step - warmup) / max(total - warmup, 1)
    return lr * 0.05 + 0.95 * lr * 0.5 * (1 + math.cos(math.pi * prog))


def held_nll(model, held, device, chunk=16):
    model.eval()
    hs, hn = 0.0, 0
    with torch.no_grad():
        for i in range(0, len(held), chunk):
            ids, mask = ec.pad_batch(held[i:i + chunk])
            ids, mask = ids.to(device), mask.to(device)
            lg = model(ids, attention_mask=mask, tau=0.1, causal=True)
            lp = F.log_softmax(lg.float(), -1)
            pick = lp[:, :-1].gather(-1, ids[:, 1:].unsqueeze(-1)).squeeze(-1)
            hs += float(-(pick * mask[:, 1:]).sum())
            hn += int(mask[:, 1:].sum())
    model.train()
    return hs / max(hn, 1)


def run(loops, steps, lr):
    torch.manual_seed(SEED)
    random.seed(SEED)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    held, train = load_seqs()

    ck = torch.load(os.path.join(HERE, "weights", "pnn_v71_best.pt"),
                    map_location="cpu", weights_only=False)
    base = LoopPNNConfig.from_dict(ck["cfg"])
    cfg = FoldConfig(base=base, K=16, r=32, n_loops=loops,
                     freeze_basis=True, cross_couple=True, n_heads=6)
    model = AetherFoldLM(cfg, init_from=None).to(dev)
    n = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                            lr=lr, weight_decay=0.01, betas=(0.9, 0.95))
    print(f"[run] loops={loops} steps={steps} params={n:,} dev={dev}", flush=True)

    model.train()
    t0 = time.time()
    rl, rn = 0.0, 0
    for step in range(steps):
        for g in opt.param_groups:
            g["lr"] = lr_at(step, steps, 200, lr)
        seqs = make_batch(train, step)
        ids, mask = ec.pad_batch(seqs)
        ids, mask = ids.to(dev), mask.to(dev)
        opt.zero_grad(set_to_none=True)
        lg = model(ids, attention_mask=mask, tau=0.1, causal=True)
        lp = F.log_softmax(lg.float(), -1)
        tgt = ids[:, 1:]
        loss = -(lp[:, :-1].gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
                 * mask[:, 1:]).sum() / mask[:, 1:].sum()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        model.clip_physics()
        rl += loss.item()
        rn += 1
        if (step + 1) % 500 == 0:
            print(f"  step {step+1:5d}/{steps} loss {rl/rn:.4f} "
                  f"{time.time()-t0:.0f}s", flush=True)
            rl, rn = 0.0, 0
    hn = held_nll(model, held, dev)
    path = os.path.join(HERE, "checkpoints", f"aetherfold_loops{loops}_exp.pt")
    torch.save({"model": model.state_dict(), "cfg": cfg.__dict__,
                "loops": loops, "held_nll": hn}, path)
    print(f"[result] loops={loops} held_nll={hn:.4f} saved={path}", flush=True)
    return hn


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--loops", type=int, default=8)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--lr", type=float, default=2e-4)
    a = ap.parse_args()
    run(a.loops, a.steps, a.lr)

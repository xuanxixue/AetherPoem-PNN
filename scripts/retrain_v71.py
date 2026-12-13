# -*- coding: utf-8 -*-
"""V7.1 同条件 from-scratch 重训（可指定步数）并保存权重。

目的：8 模型统一生成需要 V7.1 的《同条件 from-scratch》权重（磁盘上原本只有
官方 pnn_v71_best.pt，那是过拟合 + 泄漏陷阱，不能作公平生成口径）。
本脚本与 AetherFold v0.5 / 三款 Transformer 完全同配方：
  同一 42 万语料 seqs_cache.pkl、同 held 200 条、同 seed=20261129、
  同 AdamW(lr 2e-4, wd 0.01, (0.9,0.95)) + cosine + warmup 200。

用法：
  C:/Python312/python.exe retrain_v71.py --steps 20000 --suffix 20k
"""
import argparse
import json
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
from aetherpoem.loop_pnn_lm import LoopPNNLM

SEED = 20261129
HELD_OUT = 200
BATCH = 8


def lr_at(step, total, warmup, lr):
    if step < warmup:
        return lr * (step + 1) / warmup
    prog = (step - warmup) / max(total - warmup, 1)
    return lr * 0.05 + 0.95 * lr * 0.5 * (1 + math.cos(math.pi * prog))


def held_nll(model, held, device="cuda", chunk=8):
    model.eval()
    hs, hn = 0.0, 0
    with torch.no_grad():
        for i in range(0, len(held), chunk):
            ids, mask = ec.pad_batch(held[i:i + chunk])
            ids, mask = ids.to(device), mask.to(device)
            lg = model(ids, attention_mask=mask, tau=0.1, causal=True)
            if isinstance(lg, tuple):
                lg = lg[0]
            lp = F.log_softmax(lg.float(), -1)
            pick = lp[:, :-1].gather(-1, ids[:, 1:].unsqueeze(-1)).squeeze(-1)
            hs += float(-(pick * mask[:, 1:]).sum())
            hn += int(mask[:, 1:].sum())
    model.train()
    return hs / max(hn, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--suffix", type=str, default="20k")
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--eval-every", type=int, default=2000)
    ap.add_argument("--log-every", type=int, default=200)
    args = ap.parse_args()

    torch.manual_seed(SEED)
    random.seed(SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[setup] device={device} steps={args.steps} suffix={args.suffix}",
          flush=True)

    seqs = pickle.load(open(os.path.join(HERE, "checkpoints", "seqs_cache.pkl"),
                            "rb"))
    random.Random(SEED).shuffle(seqs)
    held, train_seqs = seqs[:HELD_OUT], seqs[HELD_OUT:]
    print(f"[data] held={len(held)} train={len(train_seqs)}", flush=True)

    ck = torch.load(os.path.join(HERE, "weights", "pnn_v71_best.pt"),
                    map_location="cpu", weights_only=False)
    cfg = LoopPNNConfig.from_dict(ck["cfg"])
    model = LoopPNNLM(cfg).to(device)          # 随机初始化，从头训
    n_all = sum(p.numel() for p in model.parameters())
    print(f"[model] Loop-PNN V7.1 from scratch params={n_all:,}", flush=True)

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                            lr=args.lr, weight_decay=args.wd, betas=(0.9, 0.95))

    sfx = f"_{args.suffix}" if args.suffix else ""
    out_dir = os.path.join(HERE, "checkpoints")
    os.makedirs(out_dir, exist_ok=True)
    best_path = os.path.join(out_dir, f"pnn_v71_scratch{sfx}_best.pt")
    best_val = float("inf")

    model.train()
    t0 = time.time()
    rl, rn = 0.0, 0
    for step in range(args.steps):
        lr = lr_at(step, args.steps, args.warmup, args.lr)
        for g in opt.param_groups:
            g["lr"] = lr
        rnd = random.Random(SEED + step)
        idx = rnd.sample(range(len(train_seqs)), BATCH)
        ids, mask = ec.pad_batch([train_seqs[i] for i in idx])
        ids, mask = ids.to(device), mask.to(device)
        opt.zero_grad(set_to_none=True)
        logits = model(ids, attention_mask=mask, tau=0.1, causal=True)
        if isinstance(logits, tuple):
            logits = logits[0]
        lp = F.log_softmax(logits.float(), -1)
        tgt = ids[:, 1:]
        loss = -(lp[:, :-1].gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
                 * mask[:, 1:]).sum() / mask[:, 1:].sum()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        model.clip_physics()
        rl += loss.item()
        rn += 1
        if (step + 1) % args.log_every == 0:
            el = time.time() - t0
            print(f"step {step+1:6d}/{args.steps}  loss {rl/rn:.4f}  lr {lr:.2e}  "
                  f"{el:.0f}s  {(step+1)/max(el,1e-6):.1f} step/s", flush=True)
            rl, rn = 0.0, 0
        if (step + 1) % args.eval_every == 0 or (step + 1) == args.steps:
            hn = held_nll(model, held, device)
            tag = "  <-- NEW BEST" if hn < best_val else ""
            print(f"[eval] step {step+1}  held_nll={hn:.4f}{tag}", flush=True)
            if hn < best_val:
                best_val = hn
                torch.save({"model": model.state_dict(), "cfg": cfg.__dict__,
                            "step": step + 1, "held_nll": hn}, best_path)
                print(f"[save] {best_path}", flush=True)

    print(f"\n[done] {args.steps} steps in {time.time()-t0:.0f}s", flush=True)
    if os.path.exists(best_path):
        ckb = torch.load(best_path, map_location="cpu", weights_only=False)
        print(f"[final] best step={ckb['step']} held_nll={ckb['held_nll']:.4f}")


if __name__ == "__main__":
    main()
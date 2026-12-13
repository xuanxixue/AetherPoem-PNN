# -*- coding: utf-8 -*-
"""同条件基准：V7.1 在完全相同数据/步数/held 集下能到多少？

之前的对比有严重基准错误：
  V7.1 官方 val NLL 0.0941 是在「它训练时同源语料的 val 集」上测的（它记住了那批诗）；
  换到本实验的 held 集，V7.1 只有 1.516。
本脚本用与 AetherFold 完全相同的配方从头训 V7.1，得到真正的同条件基线。
"""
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
STEPS = 3000
BATCH = 8
HELD_OUT = 200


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
    return hs / max(hn, 1)


def main():
    device = "cuda"
    torch.manual_seed(SEED)
    random.seed(SEED)

    seqs = pickle.load(open(os.path.join(HERE, "checkpoints", "seqs_cache.pkl"), "rb"))
    random.Random(SEED).shuffle(seqs)
    held, train_seqs = seqs[:HELD_OUT], seqs[HELD_OUT:]

    ck = torch.load(os.path.join(HERE, "weights", "pnn_v71_best.pt"),
                    map_location="cpu", weights_only=False)
    cfg = LoopPNNConfig.from_dict(ck["cfg"])
    model = LoopPNNLM(cfg).to(device)          # 随机初始化，从头训
    print(f"[model] Loop-PNN V7.1 from scratch  params={sum(p.numel() for p in model.parameters()):,}")

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                            lr=2e-4, weight_decay=0.01, betas=(0.9, 0.95))
    model.train()
    t0 = time.time()
    for step in range(STEPS):
        lr = lr_at(step, STEPS, 200, 2e-4)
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
        if (step + 1) % 500 == 0:
            hn = held_nll(model, held, device)
            print(f"  step {step+1:5d}  loss {loss.item():.4f}  held_nll {hn:.4f}  "
                  f"{time.time()-t0:.0f}s", flush=True)

    hn = held_nll(model, held, device)
    res = {"model": "Loop-PNN V7.1 (from scratch, 同配方)", "steps": STEPS,
           "final_loss": round(loss.item(), 4), "held_nll": round(hn, 4),
           "params": sum(p.numel() for p in model.parameters()),
           "seconds": round(time.time() - t0)}
    print("\n" + json.dumps(res, ensure_ascii=False, indent=1))
    json.dump(res, open(os.path.join(HERE, "baseline_v71_scratch.json"), "w",
                         encoding="utf-8"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
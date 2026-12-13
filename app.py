# -*- coding: utf-8 -*-
"""AetherPoem-PNN：物理神经网络古诗生成 Studio（ModelScope 创空间）。

架构：Loop PNN（纯物理，零 Transformer 组件）
  Φ = -⟨q,k⟩/√d  → 玻尔兹曼占据 A=softmax(βΦ+logΘ) → 洛伦兹共振核 K
  → 推迟相位 P=e^{-iωR/c} → 驻波叠加 → 能量归一
条件：100 个离散标签走序列 token（[<d>标签…<e><t>标题<p>正文<eos>]），
      推理期用近体诗格律表（平仄 + 韵部）做约束解码。

三条入口：
  1. 标签直选   —— 100 个离散标签多选，最稳
  2. 白话检索   —— 白话描述经 e5-small 检索 top-k 标签（自动）
  3. 自由生成   —— 无条件，只靠格律约束

模型：pnn_v71_best.pt（7.93M 参数，val NLL 0.094，标签 gap 0.076）
"""
from __future__ import annotations

import os
import sys
import json
import time
import threading
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import numpy as np
import torch
import torch.nn.functional as F

from aetherpoem.loop_pnn_lm import LoopPNNLM
from aetherpoem.pnn_v7 import LoopPNNConfig
from aetherpoem.poem_labels import LABELS
from aetherpoem.prosody import Prosody, PATTERNS, _LINE_LEN
from aetherpoem.constrained_gen import build_mask

WEIGHTS = HERE / "weights" / "pnn_v71_best.pt"
VOCAB = HERE / "weights" / "vocab.json"

# 魔搭模型仓库（Studio 环境下权重不在代码仓库里，从这里拉）
MS_REPO = os.environ.get("AETHERPOEM_REPO", "DreamStarPaint/AetherPoem-PNN")
MS_WEIGHT_FILE = "pnn_v71_best.pt"
MS_VOCAB_FILE = "vocab.json"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
CPU_THREADS = int(os.environ.get("AETHER_THREADS", "4"))
if DEVICE == "cpu":
    torch.set_num_threads(CPU_THREADS)
E5_REPO = "AI-ModelScope/multilingual-e5-small"
E5_PREFIX = "query: "

_lock = threading.Lock()   # 单卡串行生成，避免显存竞争


# ======================================================================
# 模型装载（全局单例）
# ======================================================================
class Engine:
    def __init__(self):
        self.model = None
        self.itos = None
        self.stoi = None
        self.prosody = None
        self.e5 = None
        self.e5_zl = None
        self.lock = threading.Lock()

    @staticmethod
    def _ensure_assets():
        """确保权重与词表就位。Studio 环境下从魔搭模型仓库下载。

        ⚠️ 下载方式说明（线上实测踩坑）：
        - `modelscope.hub.file_download.model_file_download` 会先做 repo_exists
          校验，对公开仓库误报 404 → 不能用。
        - `modelscope_hub.HubApi.download_file` 对公开仓库正常（实测 20MB/s），
          作为首选。
        - 直连 `/api/v1/models/{repo}/repo?Revision=master&FilePath=` 作为回退
          （大文件会 302 到 CDN，urllib 默认会跟随，但本地代理可能拦截）。
        """
        WEIGHTS.parent.mkdir(parents=True, exist_ok=True)
        if WEIGHTS.exists() and VOCAB.exists():
            return
        missing = []
        if not WEIGHTS.exists():
            missing.append((MS_WEIGHT_FILE, WEIGHTS))
        if not VOCAB.exists():
            missing.append((MS_VOCAB_FILE, VOCAB))
        if not missing:
            return
        print(f"[engine] 本地缺少 {[m[0] for m in missing]}，从魔搭 {MS_REPO} 下载 …",
              flush=True)
        import shutil
        for fname, dest in missing:
            got = False
            # ---- 首选：modelscope_hub SDK ----
            try:
                from modelscope_hub import HubApi
                api = HubApi()
                token = os.environ.get("MODELSCOPE_API_KEY")
                if token:
                    api.login(token)
                else:
                    api.login()
                p = api.download_file(repo_id=MS_REPO, repo_type="model",
                                      file_path=fname, local_dir=str(dest.parent))
                src = p if os.path.isabs(str(p)) else dest.parent / fname
                if os.path.abspath(str(src)) != os.path.abspath(str(dest)):
                    shutil.copy(src, dest)
                got = True
                print(f"[engine]   [sdk] {fname} → {dest}", flush=True)
            except Exception as e:
                print(f"[engine]   [sdk] {fname} 失败：{str(e)[:140]}", flush=True)
            # ---- 回退：直连 API ----
            if not got:
                url = (f"https://www.modelscope.cn/api/v1/models/{MS_REPO}/repo"
                       f"?Revision=master&FilePath={fname}")
                print(f"[engine]   [http] GET {url}", flush=True)
                req = urllib.request.Request(
                    url, headers={"User-Agent": "aetherpoem/1.0"})
                with urllib.request.urlopen(req, timeout=600) as resp, \
                        open(dest, "wb") as out:
                    shutil.copyfileobj(resp, out)
                print(f"[engine]   [http] {fname} → {dest}", flush=True)
            print(f"[engine]   {fname} 大小 {dest.stat().st_size/1e6:.2f} MB",
                  flush=True)

    def load(self):
        if self.model is not None:
            return
        print("[engine] 加载 Loop PNN 权重 …", flush=True)
        self._ensure_assets()
        ck = torch.load(WEIGHTS, map_location="cpu", weights_only=False)
        cfg = LoopPNNConfig.from_dict(ck["cfg"])
        model = LoopPNNLM(cfg)
        model.load_state_dict(ck["model"])
        model = model.to(DEVICE).eval()
        self.model = model
        self.cfg = cfg

        vocab = json.load(open(VOCAB, encoding="utf-8"))
        self.itos = vocab["itos"]
        self.stoi = {c: i for i, c in enumerate(self.itos)}
        self.prosody = Prosody(self.itos)
        print(f"[engine] 参数 {model.num_params():,} | 词表 {len(self.itos)} "
              f"| device={DEVICE}", flush=True)

    # ---- e5 检索器（可选，失败不阻塞主功能）----
    def try_load_e5(self):
        if self.e5 is not None:
            return True
        try:
            from transformers import AutoTokenizer, AutoModel
            print("[engine] 拉取 e5-small（标签检索用）…", flush=True)
            tok = AutoTokenizer.from_pretrained(E5_REPO)
            mdl = AutoModel.from_pretrained(E5_REPO).to(DEVICE).eval()
            self.e5 = (tok, mdl)
            self.e5_zl = self._encode(
                [nm + "：" + "、".join(kws[:8]) for nm, kws in LABELS])
            print("[engine] e5 就绪", flush=True)
            return True
        except Exception as e:
            print(f"[engine] e5 不可用（不阻塞标签检索）：{str(e)[:120]}", flush=True)
            self.e5 = None
            return False

    @torch.no_grad()
    def _encode(self, texts):
        tok, mdl = self.e5
        enc = tok([E5_PREFIX + t for t in texts], return_tensors="pt",
                  padding=True, truncation=True, max_length=128).to(DEVICE)
        o = mdl(**enc)
        m = enc["attention_mask"].unsqueeze(-1).to(o.last_hidden_state.dtype)
        v = (o.last_hidden_state * m).sum(1) / m.sum().clamp(min=1e-6)
        return F.normalize(v.float(), p=2, dim=-1)

    def retrieve_tags(self, intent, k=4):
        """白话 → top-k 标签。e5 可用则用 e5，否则退回关键词字面匹配。"""
        if self.e5 is not None:
            q = self._encode([intent])
            sim = (q @ self.e5_zl.T)[0]
            order = torch.argsort(sim, descending=True)[:k].tolist()
            return [(LABELS[i][0], float(sim[i])) for i in order]
        # ---- 关键词回退：白话中命中的标签关键词计分 ----
        scored = []
        for i, (nm, kws) in enumerate(LABELS):
            s = sum(intent.count(kw) for kw in kws)
            if nm in intent:
                s += 3
            if s > 0:
                scored.append((nm, float(s)))
        scored.sort(key=lambda x: -x[1])
        return scored[:k] if scored else [(LABELS[0][0], 0.0)]

    # ---- 标签 → 条件前缀 token ----
    def tag_prefix(self, labels):
        D, E, T = self.stoi["<d>"], self.stoi["<e>"], self.stoi["<t>"]
        s = [D]
        for i, l in enumerate(labels):
            if i:
                s.append(self.stoi.get("、", 1))
            s += [self.stoi.get(c, 1) for c in l]
        s += [E, T]
        return s

    # ---- 核心生成 ----
    @torch.no_grad()
    def generate(self, labels, meter="五绝", pattern_idx=0, temperature=0.9,
                 top_k=24, strength=0.85, title_budget=10, body_budget=64,
                 seed=-1):
        m, stoi, itos = self.model, self.stoi, self.itos
        if seed >= 0:
            torch.manual_seed(seed)
        EOS, T_ID, P_ID = stoi["<eos>"], stoi["<t>"], stoi["<p>"]
        BAD = [stoi[k] for k in ("<d>", "<e>", "<t>", "<p>", "<pad>")]
        if "<unk>" in stoi:
            BAD.append(stoi["<unk>"])
        PUNCT = [stoi[c] for c in "，。！？；、：·" if c in stoi]

        seq = self.tag_prefix(labels) if labels else [stoi["<t>"]]
        idx = torch.tensor([seq], device=DEVICE)
        cfg = self.cfg

        def fwd():
            return m(idx, tau=cfg.tau_min)[:, -1, :].float() / max(temperature, 1e-6)

        def pick(lg, ban):
            """ban 为要屏蔽的 token id 列表。空列表时不做屏蔽（不能清空整行）。"""
            lg = lg.clone()
            if len(ban):
                lg[0, ban] = -float("inf")
            v, _ = torch.topk(lg, min(top_k, lg.shape[-1]))
            lg[lg < v[:, [-1]]] = -float("inf")
            p = torch.softmax(lg, -1)
            if not torch.isfinite(p).all() or p.sum() < 0.5:
                return None
            return torch.multinomial(p, 1)

        # ---- 标题 ----
        # 古诗标题惯例 2~6 字。模型常吐重复字（「花花孤」「古古古」），
        # 这里：① 硬上限 6 字；② 禁止与前一个字重复；③ 预算用尽时强制收尾。
        title_ids = []
        MAX_TITLE = 6
        for step in range(title_budget):
            lg = fwd()
            ban = BAD + PUNCT
            if title_ids:
                # 禁止连续重复字
                ban = ban + [title_ids[-1]]
            if len(title_ids) < 2:
                ban = ban + [EOS]
            lg[0, ban] = -float("inf")
            nxt = pick(lg, [])
            if nxt is None:
                break
            if int(nxt[0, 0]) == EOS:
                break
            title_ids.append(int(nxt[0, 0]))
            idx = torch.cat([idx, nxt], 1)
            if len(title_ids) >= MAX_TITLE:
                break
        # 标题超长则截断到 6 字（保持语义完整优先）
        title_ids = title_ids[:MAX_TITLE]

        # ---- 正文 ----
        idx = torch.cat([idx, torch.tensor([[P_ID]], device=DEVICE)], 1)
        body_ids = []
        rhyme = ""
        if meter == "free":
            for _ in range(body_budget):
                lg = fwd()
                nxt = pick(lg, BAD)
                if nxt is None:
                    break
                body_ids.append(int(nxt[0, 0]))
                idx = torch.cat([idx, nxt], 1)
                if int(nxt[0, 0]) == EOS:
                    break
        else:
            pat, rhyme_flags = PATTERNS[meter][pattern_idx % len(PATTERNS[meter])]
            L = _LINE_LEN[meter]
            # 格律模式下句末标点由程序插入，模型不得再吐标点（否则出现双逗号）
            BAD_BODY = BAD + PUNCT
            for li in range(len(pat)):
                for pos in range(L):
                    want = pat[li][pos]
                    at_end = (pos == L - 1)
                    allow_r = at_end and rhyme_flags[li]
                    bias = build_mask(self.prosody, want, rhyme, allow_r,
                                      strength, device=idx.device)
                    lg = fwd() + bias
                    nxt = pick(lg, BAD_BODY)
                    if nxt is None:
                        nxt = torch.tensor([[int(self.prosody._by_tone[want][0])]],
                                           device=DEVICE)
                    tid = int(nxt[0, 0])
                    body_ids.append(tid)
                    idx = torch.cat([idx, nxt], 1)
                    if at_end and allow_r and not rhyme:
                        r = self.prosody.rhyme[tid] if tid < self.prosody.V else ""
                        if r:
                            rhyme = r
                sep = stoi.get("，", stoi.get(",", 1)) if li < len(pat) - 1 \
                    else stoi.get("。", stoi.get(".", 1))
                idx = torch.cat([idx, torch.tensor([[sep]], device=DEVICE)], 1)
                body_ids.append(sep)

        title = "".join(itos[t] for t in title_ids)
        body = "".join(itos[t] for t in body_ids)
        return title, body, body_ids, rhyme


ENGINE = Engine()


# ======================================================================
# 结构验证（用户要求的"结构验证"）
# ======================================================================
def validate_structure(body, body_ids, meter, prosody, itos):
    """检查：句数 / 每句字数 / 押韵 / 平仄合规。返回 (报告文本, 评分dict)。"""
    lines = []
    cur = []
    for t in body_ids:
        ch = itos[int(t)]
        if ch in "，。！？；":
            if cur:
                lines.append(cur)
                cur = []
        else:
            cur.append(int(t))
    if cur:
        lines.append(cur)

    detail = []
    target_lines = len(PATTERNS[meter][0][0]) if meter != "free" else 0
    target_len = _LINE_LEN.get(meter, 0)
    lens = [len(ln) for ln in lines]
    n_line_ok = (len(lines) == target_lines) if target_lines else True
    len_ok = all(x == target_len for x in lens) if target_len else True

    rhyme_rates, tone_rates = [], []
    if meter != "free" and lines:
        for pattern, rhyme_flags in PATTERNS[meter]:
            hit = tot = rhit = rtot = 0
            ref = None
            for li, ln in enumerate(lines[:len(pattern)]):
                if li >= len(pattern):
                    break
                for pos, tok in enumerate(ln):
                    if pos >= len(pattern[li]):
                        break
                    want = pattern[li][pos]
                    if pos in (1, 3, 5) or pos == len(ln) - 1:
                        tot += 1
                        if prosody.tone[tok] == want:
                            hit += 1
                    if pos == len(ln) - 1 and rhyme_flags[li]:
                        rtot += 1
                        r = prosody.rhyme[tok]
                        if ref is None:
                            ref = r
                        elif r and r == ref:
                            rhit += 1
            if tot:
                rhyme_rates.append(rhit / max(rtot, 1))
                tone_rates.append(hit / tot)

    tone_rate = max(tone_rates) if tone_rates else 0.0
    rhyme_rate = max(rhyme_rates) if rhyme_rates else 0.0

    detail.append(f"· 句数：{len(lines)} 句"
                  f"（目标 {target_lines or '不限'}）"
                  f" {'✓' if n_line_ok else '✗'}")
    detail.append(f"· 每句字数：{lens}"
                  f"（目标 {target_len or '不限'}）"
                  f" {'✓' if len_ok else '✗'}")
    if meter != "free":
        detail.append(f"· 平仄合规率（二四六分明）：{tone_rate:.0%}")
        detail.append(f"· 押韵率：{rhyme_rate:.0%}")

    score = 0.0
    if target_lines:
        score += 30 if n_line_ok else 0
    if target_len:
        score += 30 if len_ok else 0
    if meter != "free":
        score += 25 * tone_rate + 15 * rhyme_rate
    else:
        score = min(100.0, 100.0 * (len(lines) / 4.0))

    return "\n".join(detail), {
        "结构分": round(score, 1),
        "句数": len(lines),
        "字数": lens,
        "平仄合规": f"{tone_rate:.0%}",
        "押韵率": f"{rhyme_rate:.0%}",
    }


# ======================================================================
# Gradio 界面
# ======================================================================
def build_ui():
    import gradio as gr

    LABEL_NAMES = [nm for nm, _ in LABELS]

    # ⚠️ 全部组件必须包在 gr.Blocks() 上下文里。若在上下文外先调
    # gr.Markdown(...)，Gradio 5.x 的父级链会断裂，随后嵌套里的
    # Slider 报 "'Slider' object has no attribute 'page'"。
    with gr.Blocks(title="AetherPoem-PNN") as demo:
        gr.Markdown(
            """
# 🏮 AetherPoem-PNN · 物理神经网络古诗生成
**AetherMind Loop PNN** — 纯物理架构，**零 Transformer 组件**。
相干核 `Φ=-⟨q,k⟩/√d` → 玻尔兹曼占据 → 洛伦兹共振 → 推迟相位 → 驻波叠加。
模型 `pnn_v71_best.pt` · **7.93M 参数** · val NLL 0.094 · 标签条件 gap 0.076

条件来自 **100 个离散标签**（题材/时令/意象/情感/风格/人物境遇），
推理期叠加近体诗格律表（平仄 + 韵部）做约束解码。
"""
        )

        with gr.Row():
            with gr.Column(scale=3):
                tags = gr.Dropdown(
                    choices=LABEL_NAMES, multiselect=True,
                    value=["詠物", "梅花"],
                    label="① 离散标签（最多 8 个，直接决定诗的题材意象）",
                )
                intent = gr.Textbox(
                    value="寫一首詠梅的詩，清冷孤傲",
                    lines=2, label="② 白话描述（自动检索标签，可留空）",
                )
                with gr.Row():
                    auto_tag = gr.Button("🔍 白话→标签检索", variant="secondary",
                                         size="sm")
                meter = gr.Radio(
                    choices=list(PATTERNS.keys()) + ["free"],
                    value="五绝", label="③ 格律",
                )
                with gr.Row():
                    with gr.Column():
                        pattern = gr.Slider(0, 5, value=0, step=1, label="谱式",
                                            info="0=标准谱")
                        temp = gr.Slider(0.5, 1.3, value=0.9, step=0.05,
                                         label="温度")
                with gr.Row():
                    with gr.Column():
                        strength = gr.Slider(0.0, 1.0, value=0.85, step=0.05,
                                             label="格律强度")
                        seed = gr.Number(value=-1, label="随机种子", precision=0)
                go = gr.Button("✨ 生成诗词", variant="primary", size="lg")

            with gr.Column(scale=2):
                title_out = gr.Textbox(label="标题", lines=1)
                body_out = gr.Textbox(label="正文", lines=9)
                report = gr.Markdown()
                metrics = gr.JSON(label="结构验证")
                samples = gr.Markdown()

        def do_retrieve(intent_text):
            ENGINE.load()
            ENGINE.try_load_e5()
            if not intent_text.strip():
                return []
            hits = ENGINE.retrieve_tags(intent_text, k=4)
            return [nm for nm, _ in hits]

        def do_generate(tag_sel, meter_sel, pat, tp, st, sd):
            ENGINE.load()
            t0 = time.time()
            with ENGINE.lock:
                title, body, ids, rhyme = ENGINE.generate(
                    labels=tag_sel or [], meter=meter_sel,
                    pattern_idx=int(pat), temperature=float(tp),
                    strength=float(st),
                    seed=int(sd) if sd is not None and sd >= 0 else -1)
            rep, met = validate_structure(body, ids, meter_sel, ENGINE.prosody,
                                           ENGINE.itos)
            met["耗时"] = f"{time.time() - t0:.2f}s"
            met["标签"] = "、".join(tag_sel) if tag_sel else "（无条件）"
            md = f"### 结构验证\n{rep}"
            return title, body, md, met, md

        auto_tag.click(fn=do_retrieve, inputs=intent, outputs=tags)
        go.click(fn=do_generate,
                 inputs=[tags, meter, pattern, temp, strength, seed],
                 outputs=[title_out, body_out, report, metrics, samples])

    return demo, tags, intent, meter, pattern, temp, strength, seed, go


if __name__ == "__main__":
    ui, *_ = build_ui()
    ui.launch(server_name="0.0.0.0", server_port=7860, show_error=True)

# -*- coding: utf-8 -*-
"""近体诗格律约束：平仄 / 押韵查表 + 标准格律谱

设计原则
--------
- 平仄：pypinyin 声调（1/2=平，3/4=仄）+ 入声字修正表（古今音差异最大的一批）。
- 韵部：pypinyin 韵母 → 粗韵部（近似平水韵，够用于生成时的押韵约束）。
- 格律：五绝/七绝/五律/七律标准谱，遵循「一三五不论，二四六分明」，
        只在关键位（第2/4/6字）与句末施加约束，其余位置留给模型自由。
- 这是**推理期约束**，不改物理架构、不改权重。

用法见 gen_pnn_v4.py。
"""
from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from pypinyin import lazy_pinyin, Style

try:
    from opencc import OpenCC
    T2S = OpenCC("t2s")
except Exception:
    T2S = None

PING, ZE, NON_HAN = 0, 1, -1   # 平 / 仄 / 非汉字

# 平水韵入声常用字：现代普通话多读平声（一二声），但古音属仄。
# 这批字是格律合规率的最大误差源，必须显式修正。
RUSHENG = set(
    "屋木竹目服福禄谷熟肉族鹿腹菊陆轴逐牧伏宿读犊独牍椟"
    "沃玉足曲俗粟触束"
    "觉角脚药钥岳乐学"
    "质日笔室实疾一七漆悉必"
    "曷达活阔夺割"
    "黠八察杀"
    "屑节雪绝灭折"
    "药略若缚"
    "陌白百柏伯迫拍宅责席"
    "锡的笛敌"
    "职直值食蚀识"
    "缉立集急"
    "合答纳"
    "叶业接"
    "洽法"
    "别列烈裂"
    "石十拾什"
    "六国德则克刻黑北"
    "福佛拂"
    "急及级集籍"
    "寂迹昔惜"
    "客"
)

# 现代韵母 → 粗韵部（近似平水韵的「宽押」分组）
FINAL_GROUP = {
    "a": "a", "ia": "a", "ua": "a",
    "o": "o", "uo": "o", "e": "e", "ie": "ie", "üe": "ie", "ue": "ie",
    "ai": "ai", "uai": "ai", "ei": "ei", "ui": "ei",
    "ao": "ao", "iao": "ao", "ou": "ou", "iu": "ou", "iou": "ou",
    "an": "an", "ian": "an", "uan": "an", "üan": "an",
    "en": "en", "in": "en", "un": "en", "ün": "en", "uen": "en",
    "ang": "ang", "iang": "ang", "uang": "ang", "ueng": "eng",
    "eng": "eng", "ing": "eng", "ong": "eng", "iong": "eng",
    "i": "i", "ü": "i", "u": "u", "er": "er",
}

# 标准近体诗谱：0=平 1=仄。每行末字按押韵标记（1=需押平声韵）。
# 五绝：仄起首句不入韵 / 平起首句不入韵 / 仄起首句入韵 / 平起首句入韵
WUJUE = [
    ([[1, 1, 0, 0, 1], [0, 0, 1, 1, 0], [0, 0, 0, 1, 1], [1, 1, 1, 0, 0]], [False, True, False, True]),
    ([[0, 0, 0, 1, 1], [1, 1, 1, 0, 0], [1, 1, 0, 0, 1], [0, 0, 1, 1, 0]], [False, True, False, True]),
    ([[1, 1, 1, 0, 0], [0, 0, 1, 1, 0], [0, 0, 0, 1, 1], [1, 1, 1, 0, 0]], [True, True, False, True]),
    ([[0, 0, 1, 1, 0], [1, 1, 1, 0, 0], [1, 1, 0, 0, 1], [0, 0, 1, 1, 0]], [True, True, False, True]),
]
# 七绝：对应五绝前加两个字（仄起→平平仄...，平起→仄仄平...）
QIJUE = [
    ([[0, 0, 1, 1, 0, 0, 1], [1, 1, 0, 0, 1, 1, 0], [1, 1, 0, 0, 0, 1, 1], [0, 0, 1, 1, 1, 0, 0]], [False, True, False, True]),
    ([[1, 1, 0, 0, 0, 1, 1], [0, 0, 1, 1, 1, 0, 0], [0, 0, 1, 1, 0, 0, 1], [1, 1, 0, 0, 1, 1, 0]], [False, True, False, True]),
    ([[0, 0, 1, 1, 1, 0, 0], [1, 1, 0, 0, 1, 1, 0], [1, 1, 0, 0, 0, 1, 1], [0, 0, 1, 1, 1, 0, 0]], [True, True, False, True]),
    ([[1, 1, 0, 0, 1, 1, 0], [0, 0, 1, 1, 1, 0, 0], [0, 0, 1, 1, 0, 0, 1], [1, 1, 0, 0, 1, 1, 0]], [True, True, False, True]),
]
# 五律 / 七律：绝句前四句 + 后四句（「粘」规则续接）
WULV = [
    ([[1, 1, 0, 0, 1], [0, 0, 1, 1, 0], [0, 0, 0, 1, 1], [1, 1, 1, 0, 0],
      [1, 1, 0, 0, 1], [0, 0, 1, 1, 0], [0, 0, 0, 1, 1], [1, 1, 1, 0, 0]],
     [False, True, False, True, False, True, False, True]),
    ([[0, 0, 0, 1, 1], [1, 1, 1, 0, 0], [1, 1, 0, 0, 1], [0, 0, 1, 1, 0],
      [0, 0, 0, 1, 1], [1, 1, 1, 0, 0], [1, 1, 0, 0, 1], [0, 0, 1, 1, 0]],
     [False, True, False, True, False, True, False, True]),
]
QILV = [
    ([[0, 0, 1, 1, 0, 0, 1], [1, 1, 0, 0, 1, 1, 0], [1, 1, 0, 0, 0, 1, 1], [0, 0, 1, 1, 1, 0, 0],
      [0, 0, 1, 1, 0, 0, 1], [1, 1, 0, 0, 1, 1, 0], [1, 1, 0, 0, 0, 1, 1], [0, 0, 1, 1, 1, 0, 0]],
     [False, True, False, True, False, True, False, True]),
    ([[1, 1, 0, 0, 0, 1, 1], [0, 0, 1, 1, 1, 0, 0], [0, 0, 1, 1, 0, 0, 1], [1, 1, 0, 0, 1, 1, 0],
      [1, 1, 0, 0, 0, 1, 1], [0, 0, 1, 1, 1, 0, 0], [0, 0, 1, 1, 0, 0, 1], [1, 1, 0, 0, 1, 1, 0]],
     [False, True, False, True, False, True, False, True]),
]

PATTERNS = {
    "五绝": WUJUE, "七绝": QIJUE, "五律": WULV, "七律": QILV,
}
_LINE_LEN = {"五绝": 5, "七绝": 7, "五律": 5, "七律": 7}


def _simplified(ch):
    return T2S.convert(ch) if T2S else ch


def char_tone(ch):
    """单字平仄：0 平 / 1 仄 / -1 非汉字。"""
    s = _simplified(ch)
    if not ("\u4e00" <= s <= "\u9fff"):
        return NON_HAN
    if ch in RUSHENG or s in RUSHENG:
        return ZE
    py = lazy_pinyin(s, style=Style.TONE3)
    if not py or not py[0] or not py[0][-1].isdigit():
        return NON_HAN
    t = int(py[0][-1])
    return PING if t in (1, 2) else ZE


def char_rhyme(ch):
    """单字韵部（粗分组）；非汉字返回空串。"""
    s = _simplified(ch)
    if not ("\u4e00" <= s <= "\u9fff"):
        return ""
    fin = lazy_pinyin(s, style=Style.FINALS)
    if not fin:
        return ""
    f = fin[0].replace("ü", "v")
    return FINAL_GROUP.get(f, f)


class Prosody:
    """词表 → 平仄/韵部查表；预计算成 numpy 数组，采样时 O(1)。"""

    def __init__(self, itos):
        self.itos = itos
        self.V = len(itos)
        self.tone = np.full(self.V, NON_HAN, dtype=np.int8)
        self.rhyme = [""] * self.V
        for i, tok in enumerate(itos):
            if len(tok) != 1:
                continue
            self.tone[i] = char_tone(tok)
            self.rhyme[i] = char_rhyme(tok)
        self._by_tone = {}
        for t in (PING, ZE):
            self._by_tone[t] = np.where(self.tone == t)[0]
        self._by_rhyme = {}
        for i, r in enumerate(self.rhyme):
            if r:
                self._by_rhyme.setdefault(r, []).append(i)
        self._by_rhyme = {k: np.asarray(v, dtype=np.int64)
                          for k, v in self._by_rhyme.items()}

    def key_positions(self, meter, line_len=None):
        """「二四六分明」的关键位置（0-based）；句末也算。"""
        L = line_len or _LINE_LEN[meter]
        if L == 5:
            return [1, 3, 4]           # 第2、4字 + 句末
        return [1, 3, 5, 6]            # 第2、4、6字 + 句末

    def score(self, token_ids, meter):
        """给一段正文（含标点 token）打格律分，返回 (合规率, 押韵率, 明细)。"""
        P = self.itos
        pats = PATTERNS[meter]
        L = _LINE_LEN[meter]
        # 按标点切句
        lines = []
        cur = []
        for t in token_ids:
            ch = P[int(t)]
            if ch in "，。！？；、":
                if cur:
                    lines.append(cur)
                    cur = []
            else:
                cur.append(int(t))
        if cur:
            lines.append(cur)
        target_lines = pats[0][0].__len__() and len(pats[0][0])
        lines = [ln for ln in lines if len(ln) >= 2]
        if not lines:
            return 0.0, 0.0, "无有效句"
        # 对每种谱求最佳匹配
        best = (-1, None, None)
        for pattern, rhyme_flags in pats:
            hit = 0
            tot = 0
            rhit = 0
            rtot = 0
            rhyme_ref = None
            for li, ln in enumerate(lines[:len(pattern)]):
                if li >= len(pattern):
                    break
                spec = pattern[li]
                # 关键位平仄
                for pos in self.key_positions(meter, L):
                    if pos >= len(ln):
                        continue
                    tot += 1
                    if self.tone[ln[pos]] == spec[pos] and len(ln) > pos:
                        hit += 1
                # 句末押韵（偶数句/入韵句）
                if rhyme_flags[li] and len(ln):
                    r = self.rhyme[ln[-1]]
                    if r:
                        rtot += 1
                        if rhyme_ref is None:
                            rhyme_ref = r
                            rhit += 1
                        elif r == rhyme_ref:
                            rhit += 1
            rate = hit / max(tot, 1)
            if rate > best[0]:
                best = (rate, rtot and rhit / rtot or 0.0, rhyme_ref)
        return best[0], best[1], best[2] or ""


if __name__ == "__main__":
    for ch in "春风又绿江南岸白竹菊石国玉":
        print(ch, "平" if char_tone(ch) == PING else "仄", char_rhyme(ch))
    print("字表大小测试：", len(Prosody([c for c in "风花雪月山水云" ]).tone))

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""下载 Loop-PNN 模型权重到本地 weights/ 目录。

权重托管在 ModelScope（魔搭）上，本仓库只保留代码。
数据来源：
  · 模型页  https://modelscope.cn/models/DreamStarPaint/AetherPoem-PNN
  · 在线体验 https://modelscope.cn/studios/DreamStarPaint/AetherPoem-PNN

用法：
    python download_weights.py              # 下载默认权重（pnn_v71_best.pt + vocab.json）
    python download_weights.py --all        # 同时下载 from-scratch 20k 权重
    python download_weights.py --check      # 仅校验本地权重完整性，不下载

优先使用 modelscope SDK；未安装时回退到 HTTP 直连（支持断点续传）。
"""
from __future__ import annotations

import argparse
import hashlib
import os
import sys
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
WEIGHTS_DIR = HERE / "weights"

REPO_ID = "DreamStarPaint/AetherPoem-PNN"
REVISION = "master"

# 文件名 -> (魔搭仓库内路径, 期望大小(字节), 用途说明)
FILES = {
    "pnn_v71_best.pt": (
        "pnn_v71_best.pt",
        31_723_366,
        "发布权重（Stage 1 预训练，step 19,500，7,928,124 参数）",
    ),
    "vocab.json": (
        "vocab.json",
        56_127,
        "字符级词表（8,016 条）",
    ),
}

EXTRA_FILES = {
    "pnn_v71_scratch_20k_best.pt": (
        "pnn_v71_scratch_20k_best.pt",
        31_723_326,
        "同配方 from-scratch 20,000 步权重（留出集 NLL 4.4230，用于复现本文评测）",
    ),
}

HTTP_TEMPLATE = (
    "https://www.modelscope.cn/api/v1/models/{repo}/repo"
    "?Revision={rev}&FilePath={path}"
)


def _sha256(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            block = f.read(chunk)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def _download_http(dest: Path, repo_path: str, expected: int) -> None:
    """HTTP 直连下载，支持断点续传。"""
    url = HTTP_TEMPLATE.format(repo=REPO_ID, rev=REVISION, path=repo_path)
    tmp = dest.with_suffix(dest.suffix + ".part")

    existing = tmp.stat().st_size if tmp.exists() else 0
    headers = {"User-Agent": "Loop-PNN-weights/1.0"}
    if existing:
        headers["Range"] = f"bytes={existing}-"
        print(f"    断点续传（已有 {existing:,} 字节）")

    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=120) as resp:
        mode = "ab" if existing and resp.status == 206 else "wb"
        if mode == "wb":
            existing = 0
        total = existing + int(resp.headers.get("Content-Length", 0) or 0)
        done = existing
        with tmp.open(mode) as out:
            while True:
                block = resp.read(1 << 20)
                if not block:
                    break
                out.write(block)
                done += len(block)
                if total:
                    pct = 100.0 * done / total
                    print(f"\r    {done:,} / {total:,} ({pct:5.1f}%)", end="", flush=True)
    print()
    tmp.replace(dest)


def _download_sdk(dest: Path, repo_path: str, expected: int) -> bool:
    """优先走 modelscope SDK（实测 20MB/s）。失败返回 False 以便回退。"""
    try:
        from modelscope_hub import HubApi
    except Exception:
        return False
    try:
        api = HubApi()
        api.download_file(
            repo_id=REPO_ID,
            repo_type="model",
            file_path=repo_path,
            revision=REVISION,
            local_dir=str(dest.parent),
        )
        # SDK 可能保留原始文件名，若目标名不同则重命名
        produced = dest.parent / repo_path
        if produced.exists() and produced != dest:
            produced.replace(dest)
        return dest.exists()
    except Exception as e:
        print(f"    SDK 下载失败（{type(e).__name__}: {e}），回退 HTTP")
        return False


def fetch(name: str, repo_path: str, expected: int, desc: str) -> bool:
    dest = WEIGHTS_DIR / name
    print(f"\n[{name}] {desc}")
    if dest.exists() and dest.stat().st_size == expected:
        print(f"    已存在且大小一致，跳过（{expected:,} 字节）")
        return True

    WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
    ok = _download_sdk(dest, repo_path, expected)
    if not ok:
        _download_http(dest, repo_path, expected)

    if not dest.exists():
        print(f"    ❌ 下载失败")
        return False
    size = dest.stat().st_size
    if size != expected:
        print(f"    ⚠️ 大小不符：期望 {expected:,}，实际 {size:,}")
        return False
    print(f"    ✅ 完成（{size:,} 字节）  sha256={_sha256(dest)[:16]}")
    return True


def check() -> int:
    print("检查本地权重完整性：")
    ok = True
    targets = dict(FILES)
    targets.update(EXTRA_FILES)
    for name, (repo_path, expected, desc) in targets.items():
        dest = WEIGHTS_DIR / name
        if not dest.exists():
            print(f"  ⚠️ {name:<28} 缺失（{desc}）")
            ok = False
            continue
        size = dest.stat().st_size
        mark = "✅" if size == expected else "❌"
        print(f"  {mark} {name:<28} {size:>12,} / {expected:>12,} 字节")
        if size != expected:
            ok = False
    return 0 if ok else 1


def main() -> int:
    ap = argparse.ArgumentParser(description="下载 Loop-PNN 权重（托管于 ModelScope）")
    ap.add_argument("--all", action="store_true", help="同时下载 from-scratch 20k 权重")
    ap.add_argument("--check", action="store_true", help="仅校验本地权重，不下载")
    args = ap.parse_args()

    print(f"Loop-PNN 权重下载器")
    print(f"来源：ModelScope  {REPO_ID}@{REVISION}")
    print(f"目标：{WEIGHTS_DIR}")

    if args.check:
        return check()

    targets = dict(FILES)
    if args.all:
        targets.update(EXTRA_FILES)

    failed = []
    for name, (repo_path, expected, desc) in targets.items():
        if not fetch(name, repo_path, expected, desc):
            failed.append(name)

    print()
    if failed:
        print(f"❌ 以下文件失败：{', '.join(failed)}")
        print(f"   可手动下载：{HTTP_TEMPLATE.format(repo=REPO_ID, rev=REVISION, path='<文件名>')}")
        return 1
    print("✅ 全部权重就绪。运行方式：pip install -r requirements.txt && python app.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())

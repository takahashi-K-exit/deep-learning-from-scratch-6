"""配布モデル3つを codebot/ に保存する（修正版 download.sh と同じ内容。Windows でも動く）。"""
import urllib.request
from pathlib import Path

BASE = "https://huggingface.co/datasets/koki0702/zero-llm-data/resolve/main/codebot/"
OUT = Path(__file__).resolve().parent.parent / "codebot"

for name in ("model_pretrain.pt", "model_sft.pt", "model_grpo.pt"):
    target = OUT / name
    if target.exists():
        print(f"{name}: すでにあります")
        continue
    print(f"{name}: ダウンロード中...")
    partial = target.with_suffix(".part")
    urllib.request.urlretrieve(BASE + name, partial)
    partial.replace(target)
    print(f"{name}: 完了 ({target.stat().st_size / 1e6:.1f} MB)")

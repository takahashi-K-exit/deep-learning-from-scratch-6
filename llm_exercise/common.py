"""課題1・課題2で共通に使う処理（採点、分割、生成、記録）。"""
import ast
import csv
import functools
import hashlib
import json
import math
import platform
import random
import re
import subprocess
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO))

from codebot.model import GPT  # noqa: E402
from codebot.tokenizer import BPETokenizer  # noqa: E402

CODEBOT = REPO / "codebot"
MODEL_FILES = {
    "pretrain": CODEBOT / "model_pretrain.pt",
    "sft": CODEBOT / "model_sft.pt",
    "grpo": CODEBOT / "model_grpo.pt",
}


# 生成コード中の「\w」などに対する警告は、構文の可否と関係ないので表示しない
warnings.filterwarnings("ignore", category=SyntaxWarning)


# ---------- 環境・記録 ----------
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def pick_device(name="auto"):
    if name != "auto":
        return torch.device(name)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git(*args):
    try:
        return subprocess.run(["git", *args], cwd=REPO, capture_output=True,
                              text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def environment(device):
    return {
        "python": platform.python_version(),
        "os": platform.platform(),
        "torch": torch.__version__,
        "device": str(device),
        "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        "git_commit": git("rev-parse", "HEAD"),
        "git_uncommitted_changes": bool(git("status", "--porcelain", "--untracked-files=no")),
        "command": " ".join(sys.argv),
    }


def new_run_dir(name):
    path = HERE / "runs" / f"{time.strftime('%Y%m%d-%H%M%S')}_{name}"
    path.mkdir(parents=True)
    return path


def save_json(path, obj):
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def save_csv(path, rows):
    # utf-8-sig: Excel でそのまま開ける
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def md_table(rows):
    keys = list(rows[0])
    lines = ["| " + " | ".join(keys) + " |", "|" + "---|" * len(keys)]
    lines += ["| " + " | ".join(str(r[k]) for k in keys) + " |" for r in rows]
    return "\n".join(lines) + "\n"


# ---------- モデル・トークナイザ ----------
def load_tokenizer():
    tokenizer = BPETokenizer.load_from(str(CODEBOT / "merge_rules.pkl"))
    # 同じ事前トークンを何度も処理するので結果を覚えておく（出力は変わらない）
    tokenizer._encode_text = functools.lru_cache(maxsize=None)(tokenizer._encode_text)
    return tokenizer


def load_model(path, device):
    path = Path(path)
    if not path.exists():
        sys.exit(f"{path} がありません。先に python llm_exercise/download_models.py を実行してください。")
    model = GPT.load_from(str(path), device=device)
    model.eval()
    return model


def alpaca(instruction):
    """SFT・GRPO の学習と同じプロンプト形式。"""
    return f"### Instruction:\n{instruction}\n\n### Response:\n"


@torch.no_grad()
def generate_batch(model, tokenizer, prompts, max_new_tokens, temperature):
    """複数のプロンプトをまとめて生成し、応答のトークン列と終了フラグを返す。

    長さの違うプロンプトは右側を 0 で埋める。因果マスクにより、右側の埋め草は
    手前のトークンの計算に影響しない。各行の「最後の実トークン」の出力だけを使う。
    教科書の generate と違い、応答だけを返し、終了トークンは含めない。
    """
    assert not model.training, "生成は eval モードで行う"
    device = next(model.parameters()).device
    encoded = [tokenizer.encode(p) for p in prompts]
    lengths = torch.tensor([len(e) for e in encoded], device=device)
    longest = int(lengths.max())
    assert longest + max_new_tokens <= model.max_context_len, "コンテキスト長を超える"

    n = len(prompts)
    rows = torch.arange(n, device=device)
    ids = torch.zeros((n, longest + max_new_tokens), dtype=torch.long, device=device)
    for i, e in enumerate(encoded):
        ids[i, :len(e)] = torch.tensor(e, device=device)
    start = lengths.clone()
    done = torch.zeros(n, dtype=torch.bool, device=device)

    for _ in range(max_new_tokens):
        logits = model(ids[:, :int(lengths.max())])[rows, lengths - 1]
        if temperature == 0:
            next_id = logits.argmax(dim=-1)
        else:
            next_id = torch.multinomial(torch.softmax(logits / temperature, -1), 1).squeeze(-1)
        done |= next_id == tokenizer.end_token_id
        if done.all():
            break
        active = ~done
        ids[rows[active], lengths[active]] = next_id[active]
        lengths = lengths + active.long()

    responses = [ids[i, start[i]:lengths[i]].tolist() for i in range(n)]
    return responses, done.tolist()


def generate_texts(model, tokenizer, prompts, max_new_tokens, temperature, batch_size=128):
    texts, finished = [], []
    for i in range(0, len(prompts), batch_size):
        ids, done = generate_batch(model, tokenizer, prompts[i:i + batch_size],
                                   max_new_tokens, temperature)
        texts += [tokenizer.decode(x) for x in ids]
        finished += done
    return texts, finished


# ---------- 足し算 ----------
def last_number(response):
    numbers = re.findall(r"-?\d+", response)
    return int(numbers[-1]) if numbers else None


def reward(answer, response):
    """教科書の報酬関数と同じ基準（応答の最後の数値が正解と一致）。

    必ず応答部分だけを渡すこと。プロンプトも含めると、無回答でも
    「0+5=」の 5 を拾って正解になる。
    """
    return 1.0 if last_number(response) == answer else 0.0


def exact(answer, response):
    """応答が正解の数値だけである場合に正解とする、厳しい基準。"""
    return response.strip() == str(answer)


def problems_1to9():
    return [(i, j) for i in range(1, 10) for j in range(1, 10)]


def problems_outside():
    """1+1〜9+9 の範囲外の足し算。乱数を使わず全問を列挙する。"""
    one, teen = range(1, 10), range(10, 20)
    return {
        "0を含む": [(0, j) for j in range(10)] + [(i, 0) for i in one],
        "1桁と2桁": [(i, j) for i in one for j in teen] + [(j, i) for i in one for j in teen],
        "2桁と2桁": [(i, j) for i in teen for j in teen],
    }


def split_problems(seed, n_double=2, n_other=9):
    """81問を学習用と評価用に分ける。

    - a+b と b+a は必ず同じ側に置く（並べ替えただけの問題が漏れるのを防ぐ）
    - 同じ数の足し算（a+a）を両側に入れる
    - 評価用の答え（和）は学習用にも必ず現れる。学習で一度も出力していない数値を
      答えさせる問題が混ざると、足し算の汎化とは別の難しさを測ることになるため
    既定では評価用が 2 + 9*2 = 20 問、学習用が 61 問。
    """
    rng = random.Random(seed)
    doubles = [(i, i) for i in range(1, 10)]
    others = [(i, j) for i in range(1, 10) for j in range(i + 1, 10)]
    for _ in range(10000):
        held = set(rng.sample(doubles, n_double) + rng.sample(others, n_other))
        train = [(i, j) for i, j in problems_1to9() if (min(i, j), max(i, j)) not in held]
        test = [(i, j) for i, j in problems_1to9() if (min(i, j), max(i, j)) in held]
        if {i + j for i, j in test} <= {i + j for i, j in train}:
            return train, test
    raise ValueError("条件を満たす分割が見つからない")


def wilson(k, n, z=1.96):
    """正答率の95%信頼区間（Wilson法）。"""
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    center = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, center - half), min(1.0, center + half)


def evaluate_addition(model, tokenizer, problems, n_samples, max_new_tokens=32, make_prompt=alpaca):
    """temperature=0 で1回、temperature=1 で n_samples 回答えさせる。問題ごとの行を返す。"""
    prompts = [make_prompt(f"{a}+{b}=") for a, b in problems]
    greedy, finished = generate_texts(model, tokenizer, prompts, max_new_tokens, 0)
    repeated = [p for p in prompts for _ in range(n_samples)]
    sampled = generate_texts(model, tokenizer, repeated, max_new_tokens, 1.0)[0] if n_samples else []
    rows = []
    for k, (a, b) in enumerate(problems):
        mine = sampled[k * n_samples:(k + 1) * n_samples]
        rows.append({
            "a": a, "b": b, "answer": a + b, "response": greedy[k],
            "correct": int(reward(a + b, greedy[k])),
            "exact": int(exact(a + b, greedy[k])),
            "finished": int(finished[k]),
            "sampled_accuracy": round(sum(reward(a + b, r) for r in mine) / n_samples, 4)
            if n_samples else "",
        })
    return rows


def summarize_addition(rows):
    n = len(rows)
    k = sum(r["correct"] for r in rows)
    low, high = wilson(k, n)
    out = {
        "問題数": n,
        "正答率": f"{k / n:.1%} ({k}/{n})",
        "95%区間": f"{low:.0%}〜{high:.0%}",
        "数値のみで正答": f"{sum(r['exact'] for r in rows) / n:.1%}",
    }
    if rows[0]["sampled_accuracy"] != "":
        out["正答率(温度1.0)"] = f"{sum(r['sampled_accuracy'] for r in rows) / n:.1%}"
    return out


# ---------- 構文 ----------
STATEMENTS = (ast.FunctionDef, ast.ClassDef, ast.Assign, ast.AugAssign, ast.For, ast.While,
              ast.If, ast.With, ast.Import, ast.ImportFrom, ast.Return, ast.Call)


def syntax_ok(text):
    """Python として構文解析できるか。空の出力は不可とする。"""
    if not text.strip():
        return False
    try:
        ast.parse(text)
        return True
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return False


def is_code(text):
    """構文が正しく、かつ文や関数呼び出しを含むか。

    `Hello` や `16` だけの出力も Python の式としては正しいので、
    構文解析の可否だけでは「コードを書けた」ことにならない。
    """
    return syntax_ok(text) and any(isinstance(n, STATEMENTS) for n in ast.walk(ast.parse(text)))


# ---------- データ ----------
def load_sft_data():
    return json.loads((CODEBOT / "tiny_codes_sft.json").read_text(encoding="utf-8"))


def parse_addition(instruction):
    m = re.fullmatch(r"(\d+)\+(\d+)=", instruction)
    return (int(m[1]), int(m[2])) if m else None


def load_new_codes():
    text = (HERE / "data" / "new_codes.txt").read_text(encoding="utf-8")
    return [c.strip() for c in text.split("=====")]


def load_new_instructions():
    return json.loads((HERE / "data" / "new_instructions.json").read_text(encoding="utf-8"))


def load_tinycodes_docs(tokenizer):
    """学習に使われたトークン列（tiny_codes.bin）を文書ごとに分ける。"""
    tokens = np.fromfile(CODEBOT / "tiny_codes.bin", dtype=np.uint16)
    ends = np.flatnonzero(tokens == tokenizer.end_token_id)
    docs = np.split(tokens, ends)
    docs = [d[1:] if len(d) and d[0] == tokenizer.end_token_id else d for d in docs]
    return [d.tolist() for d in docs if len(d)]

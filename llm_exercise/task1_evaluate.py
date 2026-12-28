"""課題1：配布モデル3つ（事前学習・SFT・GRPO）を同じ条件で評価する。

    python llm_exercise/task1_evaluate.py
"""
import argparse
import ast
import random
import time

import torch
import torch.nn.functional as F

from common import (CODEBOT, MODEL_FILES, alpaca, environment, evaluate_addition, generate_texts,
                    is_code, load_model, load_new_codes, load_new_instructions, load_sft_data,
                    load_tinycodes_docs, load_tokenizer, md_table, new_run_dir, parse_addition,
                    pick_device, problems_1to9, problems_outside, save_csv, save_json, set_seed,
                    sha256, summarize_addition, syntax_ok)


# ---------- 損失 ----------
@torch.no_grad()
def token_loss(model, samples, batch_size=32):
    """samples: (トークン列, 損失に数えない先頭の長さ)。1トークンあたりの平均損失を返す。"""
    device = next(model.parameters()).device
    total, count = 0.0, 0
    for i in range(0, len(samples), batch_size):
        batch = [(ids[:model.max_context_len + 1], skip) for ids, skip in samples[i:i + batch_size]]
        width = max(len(ids) for ids, _ in batch)
        x = torch.zeros((len(batch), width - 1), dtype=torch.long, device=device)
        y = torch.full((len(batch), width - 1), -100, dtype=torch.long, device=device)
        for r, (ids, skip) in enumerate(batch):
            t = torch.tensor(ids, device=device)
            x[r, :len(ids) - 1] = t[:-1]
            y[r, :len(ids) - 1] = t[1:]
            y[r, :max(skip - 1, 0)] = -100
        loss = F.cross_entropy(model(x).flatten(0, 1).float(), y.flatten(),
                               ignore_index=-100, reduction="sum")
        total += loss.item()
        count += int((y != -100).sum())
    return total / count, count


def textbook_code():
    """教科書リポジトリの codebot/*.py にある関数とクラス（コメントは除く）。"""
    codes = []
    for name in ("model.py", "utils.py", "tokenizer.py"):
        tree = ast.parse((CODEBOT / name).read_text(encoding="utf-8"))
        codes += [ast.unparse(n) for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef))]
    return codes


def as_document(tokenizer, code):
    """TinyCodes の文書と同じ形（終了トークン、改行、コード、改行、終了トークン）にする。"""
    end = tokenizer.end_token_id
    return [end] + tokenizer.encode("\n" + code + "\n") + [end]


def as_chat(tokenizer, item):
    prompt = tokenizer.encode(alpaca(item["instruction"]))
    return prompt + tokenizer.encode(item["response"]) + [tokenizer.end_token_id], len(prompt)


def similar_training_docs(tokenizer, new_docs, n, rng):
    """学習データから、自作コードと同じ条件（def で始まる・構文が正しい・長さが同程度）の文書を選ぶ。"""
    shortest, longest = min(map(len, new_docs)), max(map(len, new_docs))
    candidates = load_tinycodes_docs(tokenizer)
    rng.shuffle(candidates)
    chosen = []
    for ids in candidates:
        if not shortest <= len(ids) + 2 <= longest:
            continue
        text = tokenizer.decode(ids)
        if text.strip().startswith("def ") and syntax_ok(text.strip()):
            chosen.append((ids, text.strip()))
            if len(chosen) == n:
                break
    return chosen


# ---------- 本体 ----------
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="auto")
    p.add_argument("--add-samples", type=int, default=20, help="足し算1問あたりの温度1.0での試行回数")
    p.add_argument("--code-samples", type=int, default=5, help="コード生成1問あたりの温度1.0での試行回数")
    p.add_argument("--code-tokens", type=int, default=160, help="コード生成の最大トークン数")
    p.add_argument("--add-tokens", type=int, default=32, help="足し算の最大トークン数")
    for name, path in MODEL_FILES.items():
        p.add_argument(f"--{name}", default=str(path), help=f"{name} モデルのファイル")
    args = p.parse_args()

    device = pick_device(args.device)
    out = new_run_dir("task1")
    print(f"device={device}  出力先: {out}")
    tokenizer = load_tokenizer()
    rng = random.Random(args.seed)

    # データの準備（3モデルで共通）
    end = tokenizer.end_token_id
    new_codes = load_new_codes()
    new_docs = [as_document(tokenizer, c) for c in new_codes]
    seen = similar_training_docs(tokenizer, new_docs, 200, rng)
    sft_code = [d for d in load_sft_data() if parse_addition(d["instruction"]) is None
                and is_code(d["response"])]
    new_chat = load_new_instructions()
    loss_sets = {
        ("コード", "内", "TinyCodes 200件"): [([end] + ids + [end], 1) for ids, _ in seen],
        ("コード", "外", f"自作コード {len(new_docs)}件"): [(d, 1) for d in new_docs],
        ("コード", "外", "教科書のコード"): [(as_document(tokenizer, c), 1) for c in textbook_code()],
        ("指示への応答", "内", "SFTデータ 200件"): [as_chat(tokenizer, d) for d in rng.sample(sft_code, 200)],
        ("指示への応答", "外", f"自作の指示 {len(new_chat)}件"): [as_chat(tokenizer, d) for d in new_chat],
    }

    # 続きを書かせる課題は「def ...:」の行まで、指示の課題は指示文をプロンプトにする
    def head(code):
        return "<|endoftext|>\n" + code.split("\n")[0] + "\n"

    k = len(new_codes)
    code_sets = {
        ("続きを書く", "内"): [head(t) for _, t in seen if len(t.split("\n")[0]) < 80][:k],
        ("続きを書く", "外"): [head(c) for c in new_codes],
        ("指示に従う", "内"): [alpaca(d["instruction"]) for d in rng.sample(sft_code, len(new_chat))],
        ("指示に従う", "外"): [alpaca(d["instruction"]) for d in new_chat],
    }
    add_sets = {"1+1〜9+9（学習データ内）": problems_1to9(), **problems_outside()}

    save_json(out / "config.json", {
        "args": vars(args), "environment": environment(device),
        "prompt_format": {"指示": alpaca("{指示}"), "続き": head("{def の行}"),
                          "足し算（補助）": "{a}+{b}="},
        "models": {m: {"file": getattr(args, m), "sha256": sha256(getattr(args, m))} for m in MODEL_FILES},
    })

    loss_rows, add_rows, code_rows, add_detail, code_detail = [], [], [], [], []
    for name in MODEL_FILES:
        t0 = time.time()
        model = load_model(getattr(args, name), device)
        set_seed(args.seed)  # どのモデルも同じ乱数の状態から始める

        for (kind, where, label), samples in loss_sets.items():
            loss, count = token_loss(model, samples)
            loss_rows.append({"モデル": name, "種類": kind, "学習データ": where, "データ": label,
                              "損失": f"{loss:.3f}", "トークン数": count})

        for style, make in (("指示形式", alpaca), ("式のみ", lambda q: q)):
            for label, problems in add_sets.items():
                rows = evaluate_addition(model, tokenizer, problems, args.add_samples,
                                         args.add_tokens, make)
                add_rows.append({"モデル": name, "形式": style, "範囲": label, **summarize_addition(rows)})
                add_detail += [{"model": name, "format": style, "range": label, **r} for r in rows]

        for (task, where), prompts in code_sets.items():
            for temperature, n in ((0, 1), (1.0, args.code_samples)):
                many = [q for q in prompts for _ in range(n)]
                texts, finished = generate_texts(model, tokenizer, many, args.code_tokens, temperature)
                good = 0
                for q, text, fin in zip(many, texts, finished):
                    code = q.removeprefix("<|endoftext|>") + text if task == "続きを書く" else text
                    # 見出し行だけでは構文エラーになるので、続きの部分も必ず判定に入る
                    ok = is_code(code.strip())
                    good += ok
                    code_detail.append({"model": name, "task": task, "in_training_data": where,
                                        "temperature": temperature, "prompt": q, "output": text,
                                        "syntax_ok": int(syntax_ok(code.strip())),
                                        "is_code": int(ok), "finished": int(fin)})
                code_rows.append({"モデル": name, "課題": task, "学習データ": where, "温度": temperature,
                                  "生成数": len(many), "正しいコード": f"{good / len(many):.1%}",
                                  "途中で打ち切り": f"{1 - sum(finished) / len(many):.1%}"})
        print(f"{name}: {time.time() - t0:.0f}秒")

    save_csv(out / "loss.csv", loss_rows)
    save_csv(out / "addition.csv", add_rows)
    save_csv(out / "addition_each.csv", add_detail)
    save_csv(out / "syntax.csv", code_rows)
    save_csv(out / "syntax_each.csv", code_detail)
    summary = ("# 課題1 結果の表\n\n## 損失（1トークンあたりの平均、小さいほどよい）\n\n" + md_table(loss_rows)
               + "\n## 足し算\n\n" + md_table(add_rows) + "\n## 生成コードの構文\n\n" + md_table(code_rows))
    (out / "summary.md").write_text(summary, encoding="utf-8")
    print("\n" + summary)
    print(f"保存しました: {out}")


if __name__ == "__main__":
    main()

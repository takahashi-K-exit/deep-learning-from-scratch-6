"""課題2：評価用の足し算を除いて SFT と GRPO をやり直し、直後の正答率を比べる。

    python llm_exercise/task2_generalization.py --trial   # 試走（時間の見積もり）
    python llm_exercise/task2_generalization.py           # 本番

学習の設定と損失は教科書の ch03/03_sft.py, ch03/09_grpo.py（MIT License）に合わせた。
変えた点は README.md の「教科書のコードから変えた点」に書いた。
"""
import argparse
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from tqdm import tqdm

from common import (GPT, MODEL_FILES, alpaca, environment, evaluate_addition, generate_batch,
                    load_model, load_sft_data, load_tokenizer, md_table, new_run_dir,
                    parse_addition, pick_device, reward, save_csv, save_json, set_seed, sha256,
                    split_problems, summarize_addition)


def batches(items, batch_size):
    """全件を一巡するごとに並べ替えながら、batch_size 件ずつ返し続ける。"""
    queue = []
    while True:
        while len(queue) < batch_size:
            queue += [items[i] for i in torch.randperm(len(items)).tolist()]
        yield queue[:batch_size]
        queue = queue[batch_size:]


def filter_sft_data(data, held_out):
    held_out = set(held_out)
    return [d for d in data if parse_addition(d["instruction"]) not in held_out]


# ---------- SFT ----------
def sft_batch(tokenizer, items, context_len, device):
    encoded = []
    for d in items:
        prompt = tokenizer.encode(alpaca(d["instruction"]))
        response = tokenizer.encode(d["response"]) + [tokenizer.end_token_id]
        ids = (prompt + response)[:context_len + 1]
        labels = ([-100] * len(prompt) + response)[:context_len + 1]
        encoded.append((ids[:-1], labels[1:]))
    width = max(len(x) for x, _ in encoded)
    x = torch.tensor([a + [0] * (width - len(a)) for a, _ in encoded], device=device)
    y = torch.tensor([b + [-100] * (width - len(b)) for _, b in encoded], device=device)
    return x, y


def run_sft(model, tokenizer, data, args, device):
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.sft_lr)
    model.train()
    stream, log = batches(data, args.batch_size), []
    for step in tqdm(range(args.sft_iters), desc="SFT"):
        x, y = sft_batch(tokenizer, next(stream), model.max_context_len, device)
        loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten(), ignore_index=-100)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        log.append({"step": step + 1, "loss": loss.item()})
    model.eval()
    return log


# ---------- GRPO ----------
def token_probs(model, ids):
    probs = F.softmax(model(ids)[:, :-1], dim=-1)
    return probs.gather(-1, ids[:, 1:].unsqueeze(-1)).squeeze(-1)


def grpo_loss(probs, old_probs, mask, advantages, epsilon):
    ratio = probs / (old_probs + 1e-8)
    adv = advantages.unsqueeze(-1)
    objective = torch.min(ratio * adv, ratio.clamp(1 - epsilon, 1 + epsilon) * adv) * mask[:, 1:]
    return -objective.sum() / len(probs)


def run_grpo(model, tokenizer, train, test, args, device):
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.grpo_lr)
    old_model = GPT(model.vocab_size, model.max_context_len, model.embed_dim, model.n_head,
                    model.n_layer, model.ff_dim, model.dropout_rate).to(device).eval()
    stream, log = batches(train, args.batch_size), []

    def record(step, mean_reward):
        model.eval()
        acc = {}
        for key, problems in (("train", train), ("test", test)):
            rows = evaluate_addition(model, tokenizer, problems, 0, args.add_tokens)
            acc[key] = sum(r["correct"] for r in rows) / len(rows)
        log.append({"step": step, "mean_reward": mean_reward, **acc})

    record(0, "")
    for step in tqdm(range(1, args.grpo_iters + 1), desc="GRPO"):
        problems = next(stream)
        old_model.load_state_dict(model.state_dict())

        # 1問につき group_size 個の応答を生成し、グループ内の平均との差を求める
        repeated = [q for q in problems for _ in range(args.group_size)]
        prompts = [alpaca(f"{a}+{b}=") for a, b in repeated]
        responses, _ = generate_batch(old_model, tokenizer, prompts, args.add_tokens, 1.0)
        rewards = torch.tensor([reward(a + b, tokenizer.decode(r))
                                for (a, b), r in zip(repeated, responses)])
        groups = rewards.view(-1, args.group_size)
        advantages = (groups - groups.mean(1, keepdim=True)).flatten().to(device)

        prompt_ids = [tokenizer.encode(q) for q in prompts]
        width = max(len(q) + len(r) for q, r in zip(prompt_ids, responses))
        ids = torch.zeros((len(prompts), width), dtype=torch.long)
        mask = torch.zeros((len(prompts), width))
        for i, (q, r) in enumerate(zip(prompt_ids, responses)):
            ids[i, :len(q) + len(r)] = torch.tensor(q + r)
            mask[i, len(q):len(q) + len(r)] = 1
        ids, mask = ids.to(device), mask.to(device)

        with torch.no_grad():
            old_probs = token_probs(old_model, ids)
        model.train()
        for _ in range(args.updates):
            loss = grpo_loss(token_probs(model, ids), old_probs, mask, advantages, args.epsilon)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        if step % args.eval_every == 0 or step == args.grpo_iters:
            record(step, rewards.mean().item())
    model.eval()
    return log


# ---------- まとめ ----------
def change_table(before, after):
    """同じ問題の正誤が GRPO の前後でどう変わったかを数える。"""
    pairs = [(b["correct"], a["correct"]) for b, a in zip(before, after)]
    return {"両方正解": pairs.count((1, 1)), "GRPOで正解に変化": pairs.count((0, 1)),
            "GRPOで不正解に変化": pairs.count((1, 0)), "両方不正解": pairs.count((0, 0))}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=0, help="学習と生成の乱数")
    p.add_argument("--split-seed", type=int, default=0, help="学習用と評価用の分け方")
    p.add_argument("--device", default="auto")
    p.add_argument("--pretrain", default=str(MODEL_FILES["pretrain"]))
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--sft-iters", type=int, default=500)
    p.add_argument("--sft-lr", type=float, default=3e-4)
    p.add_argument("--grpo-iters", type=int, default=500)
    p.add_argument("--grpo-lr", type=float, default=7e-6)
    p.add_argument("--group-size", type=int, default=8)
    p.add_argument("--updates", type=int, default=2)
    p.add_argument("--epsilon", type=float, default=0.2)
    p.add_argument("--eval-every", type=int, default=25)
    p.add_argument("--add-tokens", type=int, default=32)
    p.add_argument("--add-samples", type=int, default=50, help="1問あたりの温度1.0での試行回数")
    p.add_argument("--trial", action="store_true", help="SFT・GRPO を10回ずつだけ動かし、本番の時間を見積もる")
    args = p.parse_args()
    planned = (args.sft_iters, args.grpo_iters)
    if args.trial:
        args.sft_iters = args.grpo_iters = 10
        args.add_samples = 1

    device = pick_device(args.device)
    out = new_run_dir(f"task2{'-trial' if args.trial else ''}_seed{args.seed}_split{args.split_seed}")
    print(f"device={device}  出力先: {out}")
    set_seed(args.seed)
    tokenizer = load_tokenizer()
    train, test = split_problems(args.split_seed)
    sft_data = filter_sft_data(load_sft_data(), test)
    save_json(out / "config.json", {
        "args": vars(args), "environment": environment(device),
        "pretrain_sha256": sha256(args.pretrain), "prompt_format": alpaca("{a}+{b}="),
        "sft_examples": len(sft_data),
        "train_problems": [f"{a}+{b}" for a, b in train],
        "test_problems": [f"{a}+{b}" for a, b in test],
    })

    model = load_model(args.pretrain, device)
    stages, details, seconds = {}, [], {}

    def evaluate(stage):
        for key, problems in (("学習用", train), ("評価用", test)):
            rows = evaluate_addition(model, tokenizer, problems, args.add_samples, args.add_tokens)
            stages[stage, key] = rows
            details.extend({"stage": stage, "split": key, **r} for r in rows)

    t0 = time.time()
    save_csv(out / "sft_log.csv", run_sft(model, tokenizer, sft_data, args, device))
    seconds["sft"] = time.time() - t0
    model.save(str(out / "model_sft.pt"))
    evaluate("SFT直後")
    if args.trial and MODEL_FILES["sft"].exists():
        # SFT 10回だけのモデルは応答が止まらず遅いので、時間の測定には配布の SFT モデルを使う
        model = load_model(MODEL_FILES["sft"], device)

    t0 = time.time()
    log = run_grpo(model, tokenizer, train, test, args, device)
    seconds["grpo"] = time.time() - t0
    save_csv(out / "grpo_log.csv", log)
    model.save(str(out / "model_grpo.pt"))
    evaluate("GRPO後")

    if args.trial:
        minutes = (seconds["sft"] * planned[0] + seconds["grpo"] * planned[1]) / 10 / 60
        print(f"\n試走の結果: 本番は約 {minutes:.0f} 分の見込み（SFT {planned[0]}回、GRPO {planned[1]}回）")
        return

    save_csv(out / "addition_each.csv", details)
    save_json(out / "seconds.json", seconds)
    table = [{"段階": s, "問題": k, **summarize_addition(rows)} for (s, k), rows in stages.items()]
    changes = [{"問題": k, **change_table(stages["SFT直後", k], stages["GRPO後", k])}
               for k in ("学習用", "評価用")]
    save_csv(out / "results.csv", table)

    plt.figure(figsize=(7, 4))
    for key, label in (("train", "train problems"), ("test", "held-out problems")):
        plt.plot([r["step"] for r in log], [r[key] * 100 for r in log], marker="o", ms=3, label=label)
    plt.xlabel("GRPO iteration")
    plt.ylabel("Accuracy (%)")
    plt.ylim(-3, 103)
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out / "grpo_accuracy.png", dpi=150)

    summary = ("# 課題2 結果の表\n\n## 正答率\n\n" + md_table(table)
               + "\n## 問題ごとの変化（temperature=0）\n\n" + md_table(changes)
               + f"\n評価用の問題: {', '.join(f'{a}+{b}' for a, b in test)}\n\n"
               + f"学習時間: SFT {seconds['sft'] / 60:.1f} 分、GRPO {seconds['grpo'] / 60:.1f} 分\n")
    (out / "summary.md").write_text(summary, encoding="utf-8")
    print("\n" + summary)
    print(f"保存しました: {out}")


if __name__ == "__main__":
    main()

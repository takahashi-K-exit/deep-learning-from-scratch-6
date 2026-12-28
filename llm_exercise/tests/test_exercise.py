"""評価コードのテスト。配布モデルがなくても動く（小さな乱数モデルを使う）。

    python -m pytest llm_exercise/tests -q
"""
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common as c  # noqa: E402
import task1_evaluate as t1  # noqa: E402
import task2_generalization as t2  # noqa: E402
from codebot.utils import generate  # noqa: E402


@pytest.fixture(scope="module")
def tokenizer():
    return c.load_tokenizer()


@pytest.fixture(scope="module")
def model(tokenizer):
    torch.manual_seed(0)
    return c.GPT(tokenizer.vocab_size, 256, 32, 2, 2, 64, 0.1).eval()


# ---------- 採点 ----------
@pytest.mark.parametrize("response, expected", [
    ("7", 1), ("The answer is 7", 1), ("3+4=7", 1), ("7\n", 1),
    ("", 0), ("seven", 0), ("17", 0), ("-7", 0), ("7 or 8", 0),
])
def test_reward(response, expected):
    assert c.reward(7, response) == expected


def test_exact_is_stricter():
    assert c.exact(7, "7\n")
    assert not c.exact(7, "3+4=7")


def test_prompt_must_not_be_scored():
    # プロンプトごと採点すると、無回答の 0+5 が正解になってしまう
    assert c.reward(5, c.alpaca("0+5=") + "") == 1
    assert c.reward(5, "") == 0


def test_syntax():
    assert c.is_code("def f(x):\n    return x")
    assert c.is_code("print('a')")
    assert not c.syntax_ok("def f(x):")
    assert not c.syntax_ok("  \n")
    assert c.syntax_ok("Hello") and not c.is_code("Hello")
    assert c.syntax_ok("16") and not c.is_code("16")


def test_wilson():
    low, high = c.wilson(10, 20)
    assert low == pytest.approx(0.299, abs=1e-3) and high == pytest.approx(0.701, abs=1e-3)
    assert c.wilson(20, 20)[1] == pytest.approx(1)


# ---------- 分割と漏れ ----------
@pytest.mark.parametrize("seed", range(20))
def test_split(seed):
    train, test = c.split_problems(seed)
    assert len(train) == 61 and len(test) == 20
    assert sorted(train + test) == c.problems_1to9()
    assert not {tuple(sorted(p)) for p in train} & {tuple(sorted(p)) for p in test}
    assert {a + b for a, b in test} <= {a + b for a, b in train}
    assert c.split_problems(seed) == (train, test)


def test_sft_data_contains_all_81_and_filter_removes_only_test():
    data = c.load_sft_data()
    found = {c.parse_addition(d["instruction"]) for d in data} - {None}
    assert found == set(c.problems_1to9())
    _, test = c.split_problems(0)
    kept = t2.filter_sft_data(data, test)
    assert len(kept) == len(data) - 20
    assert not {c.parse_addition(d["instruction"]) for d in kept} & set(test)


def test_outside_problems_are_outside():
    inside = set(c.problems_1to9())
    for problems in c.problems_outside().values():
        assert not inside & set(problems) and len(problems) == len(set(problems))


def test_new_data_is_not_in_training_data():
    corpus = (c.CODEBOT / "tiny_codes.txt").read_text(encoding="utf-8")
    for code in c.load_new_codes():
        assert c.is_code(code)
        assert code not in corpus
        assert code.split("(")[0] + "(" not in corpus  # 関数名も学習データにない
    seen = {d["instruction"].lower() for d in c.load_sft_data()}
    for d in c.load_new_instructions():
        assert d["instruction"].lower() not in seen
        assert c.is_code(d["response"])


# ---------- 生成 ----------
def test_batch_generation_matches_textbook(model, tokenizer):
    # 長さの違うプロンプトをまとめても、教科書の generate（1件ずつ）と同じ結果になる
    prompts = [c.alpaca("1+2="), c.alpaca("print the word hello"), "def f(x):\n"]
    ids, _ = c.generate_batch(model, tokenizer, prompts, 20, 0)
    for prompt, got in zip(prompts, ids):
        assert prompt + tokenizer.decode(got) == generate(model, tokenizer, prompt, 20, 0)


def test_generation_stops_at_end_token(model, tokenizer):
    class AlwaysEnd(torch.nn.Module):
        max_context_len = 256

        def __init__(self):
            super().__init__()
            self.p = torch.nn.Parameter(torch.zeros(1))

        def forward(self, ids):
            out = torch.zeros(*ids.shape, tokenizer.vocab_size)
            out[..., tokenizer.end_token_id] = 1
            return out

    assert c.generate_batch(AlwaysEnd().eval(), tokenizer, ["a", "b c"], 5, 0) == ([[], []], [True, True])


# ---------- 損失 ----------
def test_token_loss_matches_direct_calculation(model, tokenizer):
    a, b = tokenizer.encode("x = 1 + 2\nprint(x)"), tokenizer.encode("y = 3")
    loss, count = t1.token_loss(model, [(a, 1), (b, 3)])
    expected = 0.0
    for ids, skip in ((a, 1), (b, 3)):
        logp = model(torch.tensor([ids]))[0].log_softmax(-1)
        expected -= sum(logp[i - 1, ids[i]].item() for i in range(skip, len(ids)))
    assert count == (len(a) - 1) + (len(b) - 3)
    assert loss == pytest.approx(expected / count, rel=1e-4)


def test_sft_labels_cover_only_response(tokenizer):
    item = {"instruction": "1+2=", "response": "3"}
    _, y = t2.sft_batch(tokenizer, [item, {"instruction": "print", "response": "print('long')"}], 256, "cpu")
    assert [t for t in y[0].tolist() if t != -100] == tokenizer.encode("3") + [tokenizer.end_token_id]


def test_grpo_loss_direction():
    # 良い応答（advantage>0）の確率が上がるほど損失は下がる
    old, mask, adv = torch.full((2, 1), 0.5), torch.ones(2, 2), torch.tensor([0.5, -0.5])
    better = t2.grpo_loss(torch.tensor([[0.55], [0.45]]), old, mask, adv, 0.2)
    worse = t2.grpo_loss(torch.tensor([[0.45], [0.55]]), old, mask, adv, 0.2)
    assert better < worse


def test_change_table():
    def rows(*values):
        return [{"correct": v} for v in values]
    assert list(t2.change_table(rows(1, 0, 1, 0), rows(1, 1, 0, 0)).values()) == [1, 1, 1, 1]

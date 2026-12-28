# LLM演習 課題1・課題2（必須部分）

教科書『ゼロから作る Deep Learning ❻』の公式リポジトリ
[oreilly-japan/deep-learning-from-scratch-6](https://github.com/oreilly-japan/deep-learning-from-scratch-6)（MIT License）に、
この `llm_exercise` フォルダを追加して使う。動作確認に使った版は `c9b6e2e`。

## 手順

コマンドはすべてリポジトリの一番上のフォルダで実行する。

### 1. 準備

1. GitHub で公式リポジトリを Fork し、自分の Fork を `git clone` する。
2. この `llm_exercise` フォルダを、`codebot` や `ch03` と同じ階層に置く。
3. ライブラリを入れる（Windows PowerShell の例）。

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
# NVIDIA の PC では、先に GPU 版の PyTorch を入れる。
# コマンドは https://pytorch.org/get-started/locally/ で自分の環境を選んで表示されるものを使う。
pip install -r llm_exercise/requirements.txt
python -c "import torch; print(torch.cuda.is_available())"
```

最後の行が `True` なら NVIDIA の GPU を使える。`False` なら CPU で動く（Iris Xe は使われない）。

### 2. テストとモデルの取得

```
python -m pytest llm_exercise/tests -q
python llm_exercise/download_models.py
```

### 3. 仮説を書いてコミットする

`report.md` の「目的と仮説」を**実験の前に**書き、コミットする。コミットの日時が、先に書いた記録になる。

```
git add llm_exercise
git commit -m "Add LLM exercise code and hypotheses"
```

### 4. 実験

```
python llm_exercise/task1_evaluate.py
python llm_exercise/task2_generalization.py --trial
python llm_exercise/task2_generalization.py
```

`--trial` は本番の時間を見積もる。10回分の時間に評価の時間も含めて延ばすので、長めに出る。
時間に余裕があれば `--seed 1`、`--seed 2` も実行すると、学習ごとのばらつきも示せる。

### 5. 結果

`llm_exercise/runs/日時_課題名/` に実行ごとに保存される。

| ファイル | 内容 |
|---|---|
| `summary.md` | レポートに貼る結果の表 |
| `config.json` | シード、設定、実行環境、コミット、モデルのハッシュ、プロンプト形式、問題の分割 |
| `*_each.csv` | 1問ごとの応答と正誤（考察で例を挙げるときに使う） |
| `grpo_accuracy.png` | GRPO 中の正答率の推移（課題2） |

最後に `git add llm_exercise`、`git commit`、`git push` する。モデル（`.pt`）は対象外になっている。

## 測り方

### 課題1

- **損失**：1トークンあたりの平均の交差エントロピー。
  - 学習データ内のコードは、自作コードと条件をそろえた（`def` で始まる、構文が正しい、長さが同程度）。
  - 学習データ外は、自作コード20件（関数名も含めて TinyCodes にないことをテストで確認）と、教科書の `codebot/*.py`。
  - 指示への応答では、応答部分だけを損失に数える。
- **足し算**：応答の**最後の数値**が正解と一致すれば正答（教科書の報酬関数と同じ基準）。応答が正解の数値だけの場合に限る厳しい基準も並べる。
  - 範囲外は「0を含む」「1桁と2桁」「2桁と2桁」に分け、全問を試す。
  - 事前学習モデルは指示形式を学んでいないので、式だけのプロンプト（`3+5=`）でも測る。
- **構文**：Python として解析でき、かつ文や関数呼び出しを含む割合。`Hello` や `16` だけの出力も式としては正しいため、解析できるだけでは数えない。

### 課題2

- 81問を学習用61問、評価用20問に分ける。評価用は SFT データからも GRPO の問題からも除く。
  - `3+5` と `5+3` は同じ側に置く。並べ替えただけの問題が漏れるのを防ぐため。
  - 評価用の答え（和）は、学習用にも必ず出てくるようにする。
- 応答は最大32トークンで打ち切る。

### ばらつきの示し方

- 「95%区間」は、temperature=0 の正答率の Wilson 信頼区間。問題数が少ないことによる不確かさを表す。
- 「正答率(温度1.0)」は、同じ問題に複数回答えさせた平均。
- どちらも1回の学習の中での値で、学習をやり直したときのばらつきは含まない。

## 教科書のコードから変えた点

- 生成をまとめて行う。教科書の1件ずつの生成と結果が一致することをテストで確認した（temperature=0）。
- 採点には応答部分だけを渡す。教科書の学習中の評価はプロンプトを含む全文を渡しており、`0+5=` のような問題では無回答でも正解になる。
- 応答を文字列に戻して再びトークン化せず、生成したトークン列をそのまま学習に使う。
- データを一巡するたびに並べ替える。教科書の `cycle(dataloader)` は最初の一巡の並びを繰り返す。
- GRPO の生成は最大32トークン（教科書は1000）。
- 学習率、反復回数、バッチサイズ、グループサイズなどは教科書と同じ。

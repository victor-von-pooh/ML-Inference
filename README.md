# ML-Inference

「機械学習を全て GUI 上で行う」うちの「推論」の段階を担当するライブラリ. 学習したモデルで新しいデータを推論し, 予測から結論と意思決定の材料を出す. 画面のアプリは [ML-Provide](https://github.com/victor-von-pooh/ML-Provide).

## できること

- **推論パッケージ**: 次の 3 つを 1 つのディレクトリにまとめる: モデルの定義 (ML-ModelControl), 学習した重み (ML-Found の実験), 前処理 (ML-EDA のデータセット). 作るときに, 見本を推論できることを確認する
- **予測**: 新しいデータに学習時と同じ前処理をかけて推論し, クラスの名前と確率, または元の単位の値で返す. 予測できない行 (前処理の後に欠損がある行, 中身を読めない行) は, 理由を付けて飛ばす. 領域, 点群, ベクトル, 文, 生成した表, 音声の中の時間の区間などの出力も扱う. 拡散モデルのサンプリングのような繰り返しの手順も扱う
- **結論**: 次の決め方で予測をまとめる: 信頼度の低い予測を保留にする, 決めた確率のしきい値で陽性と判定する, 値を区間に分ける, 列の値ごとに集計する. 全体のまとめは日本語の文でも返す
- **何期も先の予測と列の重要度**: 予測した値を次の入力に使い, 先の行を順に埋める. また, どの列が予測を動かしているかを, 列の値の並べ替えで求める
- **意思決定**: 予測から, 次の行動 (量, 選ぶ対象, 人が確認する対象) と, 見込みの利益と損を出す. 過去のデータでバックテストし, 単純な方法や今のやり方と比べる (今のやり方は, 問題の設定と同じ決まりでも書ける). 新しい実績が貯まったら, その実績で予測誤差を測り直す
- **方策パッケージ**: ML-Found が書き出す強化学習の方策を読み, 観測から行動を返す. 安全上の制約 (行動の範囲, 止める条件, 範囲を外れたときの動作) を当てた結果も返す. 実機では動かさない
- **既製のモデルの推論パッケージ**: 学習しない既製のモデル (torchvision の学習済みの画像分類モデルなど) を推論パッケージにする. 重みのバージョンと hash を固定し, クラス名の表と前処理を持たせる. クラスの予測の他に, 分類の最終層の手前の出力を埋め込みとして返せる
- **ランキングの推論パッケージ**: ユーザーとアイテムの 2 タワーモデル (ML-Quest のランキングの雛形の実験) から, アイテムの埋め込みを索引に持つ推論パッケージを作る. ユーザーごとに, 上位 K 件のアイテムと点数を返す. 前に反応したアイテムを除くかどうかを選べる. 後の反応から Recall@K と NDCG を計算する
- **グループ分けの推論パッケージ**: 表の行の埋め込みとグループの中心 (ML-Quest のクラスタリングの雛形の実験) から推論パッケージを作る. パッケージには, 列のエンコードとグループの安定性も持たせる. 新しい行を最も近いグループに割り当て, 次のものを返す: グループごとの件数と特徴 (グループの要約), グループの中心に近い行 (代表の行). 既製のモデルの埋め込みで写真をグループに分ける推論パッケージも作れる
- **異常スコアの推論パッケージ**: 異常スコアの決め方 (ML-Quest の異常検知の雛形の実験. オートエンコーダーか, 距離に基づく異常スコア) から推論パッケージを作る. この決め方は, 正常の行が多い表から学ぶ. 新しい行の異常スコアを出し, 異常スコアの高い順に, 人が確認できる件数の上限まで人の確認に回す. 人が確認した結果は, 1 件ずつ推論の結果の隣に記録する
- **効果の推論パッケージ**: 処置の効果を見積もるモデル (ML-Quest の効果の見積もりの雛形の実験) から推論パッケージを作る. モデルは無作為に配った記録から学び, 処置群と対照群の 2 つの予測か, 処置の列を入力に足した 1 つの予測のどちらかの形をとる. 新しい行の効果 (例: クーポンを配ったときに購入の確率がどれだけ上がるか) を見積もり, 効果の高い順に, 配る数の上限まで配る. 結論には, 実験の Qini 係数と上位 K 割の効果の差を載せる. 処置と結果の列がある表では, これらを計算し直す
- **値段の推論パッケージ**: 値段を入力に入れて販売数を予測するモデル (ML-Quest の, 値段の変更を判断する雛形の実験) から推論パッケージを作る. モデルは, 試しに値段を変えた売れ行きの記録から学ぶ. 推論では, 新しい行の値段を今の値段とし, 候補の値段ごとに販売数を予測する. そして, 変更幅の上限の中で, 見込みの利益 ((値段 − 原価) × 予測した数) が最も大きい値段を選ぶ. 結論には, 実験の誤差, 弾力性, 見込みの利益の比較を載せる. 販売数の列がある表では, 誤差を計算し直す
- **需要の推論パッケージ**: 予測期間の需要の分位点を予測するモデル (ML-Quest の, 需要の予測と発注を学習するスクリプトの実験) から推論パッケージを作る. モデルは, 商品ごとの日ごとの販売数の記録から学ぶ. 推論では, 日ごとの記録の表で商品ごとに最後の日を発注日とし, 予測期間の需要の分位点を予測する. 発注数は, 品切れの損と売れ残りの損の比から決まる水準の分位点から, 在庫の数を引いて求め, 発注数の上限の中で発注する. 結論には, 見込みの損と, 前の期間と同じ数を発注する方法との比較を出す
- **検索の推論パッケージ**: 既製のモデルの埋め込みの索引 (ML-Quest の似た写真を探す雛形の成果物) から推論パッケージを作る. 埋め込みのモデルは学習しない. クエリの写真ごとに, 登録した写真からコサイン類似度の高い順に上位 K 件を返す. クエリ 1 件ごとの待ち時間を測り, 上限を超えたクエリの数を通知する. 結論には, 雛形で測った Recall@K と NDCG@K を載せる
- **見本の推論パッケージ**: 表か文のデータから小さなモデルをその場で学習し, 画面の操作を試すための推論パッケージを作る

前処理には [ML-EDA](https://github.com/victor-von-pooh/ML-EDA) を, モデルの組み立てには [ML-ModelControl](https://github.com/victor-von-pooh/ML-ModelControl) を使い, [ML-Found](https://github.com/victor-von-pooh/ML-Found) で学習した重みを読む.

## どのアプリから使われるか

| 相手 | 使うもの |
| --- | --- |
| ML-Provide (推論) | 推論パッケージの作成と確認 (種類ごとの関数は, ランキングが `make_rank_bundle` と `rank_metrics`, 文, 時間の区間, 音声が `truth_metric`, グループ分けが `make_group_bundle`, `group_summary`, `group_representatives`, `group_far`, 異常スコアが `make_anomaly_bundle`, 効果が `make_uplift_bundle`, 値段が `make_price_bundle`, 需要が `make_demand_bundle`). 人の確認の記録 (`record_review`, `read_reviews`). バージョン 2 のデータセットの説明 (`describe_items`). 予測と同じ方法でのデータの読み込み (`read_source`). 正解の種類と出どころ (`target_of`, `origin_sentence`). 答えに使った最も新しい値が何期前か (`newest_lag`) と, 手元の値で出せる先の行の追加 (`future_rows`, `blank_future`, `time_keys`). 結論 (決め方の項目 `RULE_KEYS`, 件数だけの結論 `conclude_outputs`, 要約から作る文 `summary_sentences`). 撮影の深度から点への変換 (`backproject`). 意思決定. 先の予測と列の重要度. 方策パッケージ. 自作の繰り返しの手順 (`register_procedure`, `PROCEDURES`) と自作の部品 (`register_units`) の登録. 問題の設定 (ML-Quest) で決めた損得と今のやり方は, 画面が引数で渡す |
| ML-Found の学習スクリプト (ML-Quest の雛形を含む) | 学習の後に `make_bundle` で, 実験のディレクトリの中に推論パッケージを作る |

## 導入

Python 3.10 以上.

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu   # GPU を使う場合は PyTorch の案内に従う
pip install \
    "ml-eda @ git+https://github.com/victor-von-pooh/ML-EDA.git" \
    "ml-modelcontrol @ git+https://github.com/victor-von-pooh/ML-ModelControl.git" \
    "ml-inference @ git+https://github.com/victor-von-pooh/ML-Inference.git"
```

ML-EDA と ML-ModelControl は PyPI に無いので, 同じコマンドで各リポジトリの `main` から入れる. 依存の取得先は `pyproject.toml` の `[tool.uv.sources]` に書いてあり, uv はそれを読んで取得する. pip は `[tool.uv.sources]` を読まないので, 上のように 2 つを git の URL で並べて入れる. 並べ忘れると, pip は同じ名前のパッケージを PyPI で探し, 見つからずに止まる. uv で入れる場合は `[tool.uv.sources]` が効くので, 並べなくてよい. pyarrow は依存に含む. ML-EDA が書き出すデータセットは, pyarrow があれば parquet になるので, それを読むためである. 画像, Excel, サブワードに分けた文を読む場合は, 上のコマンドの最後を `"ml-inference[all] @ git+https://github.com/victor-von-pooh/ML-Inference.git"` にして, ML-EDA の任意の依存も入れる. 既製のモデル (BERT, wav2vec 2.0, Whisper など) の前処理で書き出した文や音声を推論する場合と, 既製のモデルのノード (`hf.*`) を使うモデルを推論する場合は, `ml-inference[huggingface]` にして transformers も入れる. ML-EDA と ML-ModelControl の同じ名前の extra を入れるもので, `all` には入らない.

開発する場合は, リポジトリを clone してインストールし, `pytest` でテストする.

```bash
git clone https://github.com/victor-von-pooh/ML-Inference.git
cd ML-Inference
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install \
    "ml-eda @ git+https://github.com/victor-von-pooh/ML-EDA.git" \
    "ml-modelcontrol @ git+https://github.com/victor-von-pooh/ML-ModelControl.git" \
    -e ".[dev]"
pytest
```

本物の重み (torchvision の resnet18) をダウンロードするテストは, 既定の `pytest` では実行しない. `pip install torchvision` の後に `pytest -m network` で実行する.

## 使い方

### 推論パッケージを作る

学習の後に, 次の 3 つから作る: モデルの定義, ML-EDA で書き出したデータセット, ML-Found の実験のディレクトリ (または重みのファイル).

```python
from ml_inference import make_bundle

make_bundle(
    path="bundles/reviews",                            # 作る場所
    spec="models/classifier.yaml",                     # モデルの定義 (ファイルか辞書)
    dataset="outputs/dataset",                         # ML-EDA で書き出したデータセット
    weights="outputs/classifier/2026-11-16/10-00-00",  # 実験のディレクトリか重みのファイル
    conclusion={"min_confidence": 0.7},                # 結論の決め方の既定値 (任意)
)
```

作るときには, 学習用の見本を推論し, 入力の形と出力の次元を確認する. また, 検証用の分割で評価し, 実験の記録と比べる (合わなければ `notes` に注意を書く). 次の項目の書き方は, [docs/DESIGN.md](docs/DESIGN.md) の「推論パッケージの形」にある: 入力が複数あるモデルや, 系列の先頭に番号を足すモデルの入力 (`inputs`), 使う出力 (`output`), 目的変数の標準化 (`target_scale`).

### 学習スクリプトの最後に作る (推奨)

学習スクリプトが前処理の外でしたこと (系列の先頭に足した番号, 目的変数の標準化など) は, レシピとモデルの定義からは分からない. それを知っている学習スクリプトが, 学習の最後に実験のディレクトリの中に推論パッケージを作れば, 書き忘れが起きない (実験のディレクトリには, 学習のプロジェクトが自分のファイルを足してよい. これは ML-Found との取り決め).

```python
# ML-Found の学習スクリプトの最後 (fit の後)
from pathlib import Path

from ml_inference import make_bundle

info = make_bundle(
    Path(experiment.run_dir) / "inference",
    spec="models/regressor.yaml",
    dataset="outputs/dataset",
    weights=experiment.run_dir,                        # final_model.pt と run.json
    target_scale={"center": center, "scale": scale},   # 目的の値を標準化して学習した場合
)
experiment.logger.info(f"推論パッケージの検証用の評価: {info['check']}")
```

`info["check"]` の `matches` が `False` の場合は, 前処理の外でしたことを書き忘れたか, 指標の計算方法が違うことを疑う.

### 推論して結論を出す

推論するデータは次のどれか: 学習時と同じ列があるファイル (目的変数の列は有っても無くてもよい), 表 (`DataFrame`), 画像, 点群, 音声のファイルかディレクトリ.

```python
from ml_inference import infer, write_result

result = infer("bundles/reviews", "new_reviews.csv")   # 学習のときと同じ読み込みで読む
print("\n".join(result["sentences"]))
# 1,000 件のうち 1,000 件を予測
# 良い 612 件 (61.2 %), 悪い 321 件 (32.1 %), 保留 67 件 (6.7 %)

write_result(result, "results/reviews")   # predictions.csv と result.yaml
```

`result["frame"]` は, 元の列に `status`, `reason`, `prediction`, `confidence`, `p:<クラス>`, `decision` を足した `DataFrame`. 予測だけが必要な場合は `predict(bundle, source)` を使う (読み込みの設定は `options`, 1 回に処理する件数は `batch_size`, デバイスは `device`). 推論パッケージの説明は `describe_bundle(bundle)` で得る. 結論の決め方を変える場合は `infer(..., rules={...})` を使う (項目は下の表). 渡した値は推論パッケージの既定値を上書きし, 値を `None` にすると既定値を消す. `positive` と `min_confidence` は一緒に使えないので, 渡した方を使う.

| 決め方 | タスク | 意味 |
| --- | --- | --- |
| `min_confidence` | 分類 | 予測したクラスの確率がこれより低い行を「保留」にする |
| `positive`, `threshold` | 2 クラスの分類 | `positive` のクラスの確率が `threshold` 以上なら `positive` と判定する |
| `bands` | 回帰, 予測 | `[{label: 少ない, upper: 100}, {label: 多い}]` のような値の区間 |
| `group_by` | 全て | 列の値ごとに, 件数, 判断の内訳, 値の合計などを集計する |

書き出した結果は `read_result(path)` で読み込み直せる (表は `frame`). 数に見える文字列 (`"001"`) や, 欠損のある整数の列は, そのまま読み込み直すと値が変わる. そこで `write_result` はその列の型を `result.yaml` の `column_types` に残し (結果の形のバージョン 3), `read_result` は文字列か, 欠損を持てる整数型 (`Int64`) で読む. 数と文字列が混ざる列 (`962.8` と `"abc"` など) には `mixed` を残し (結果の形のバージョン 4), 値ごとの型 (数は数, 文字列は文字列) で読む. これは, どの種類の推論パッケージの結果でも同じ (DESIGN の「書き出し」). 呼び出し側の都合で列の型を決めたい場合は, `read_result(path, override_types={"status": "text"}, fallback_types={"rank": "integer"})` のように渡す. `override_types` は `column_types` より優先して当て, `fallback_types` は `column_types` に無い列だけに当てる. 型は `text` か `integer`.

書き出したデータセットの分割 (学習に使わなかったテスト用の分割など) は, 名前で指定すれば, 前処理をかけずに推論できる. これは表と時系列の推論パッケージだけの機能で, 推論パッケージを作ったときと同じ前処理のデータセットに限る. 目的変数の列は元の値に戻るので, 同じ辞書を `remeasure` と `backtest` にも渡せる. 結果には, `split` に分割の名前を残す (結果の形のバージョン 5).

```python
result = infer("bundles/churn", {"dataset": "outputs/dataset", "split": "test"})
```

### 構造のある出力, ベクトル, 繰り返しの手順 (推論パッケージのバージョン 3)

推論パッケージは, 役割 (`role`) と出力の形 (`form`: `class`, `value`, `distribution`, `mask`, `point_cloud`, `vector`, `text`, `image`, `table`, `segments`, `audio` など) があり, 出力の形ごとに読み方を変える. 省略すると, タスクから決める (分類は `class`, 回帰と予測は `value`). バージョン 1 と 2 の推論パッケージも, そのまま読める.

```python
from ml_inference import infer, make_bundle, predict, write_result

# 埋め込みのモデル (出力がベクトル). 正解の無いデータセットでも作れる
make_bundle("bundles/embed", spec, "outputs/dataset", weights, form="vector")
result = infer("bundles/embed", "new_rows.csv")
write_result(result, "results/embed")   # 配列は artifacts/000000.npy など, 表の artifact の列から指す

# 拡散のモデル. 手順の名前, 回数, 乱数の種を推論パッケージに書く. 条件の無い生成は
# データセットの代わりに None を渡し (ノイズだけの推論パッケージ. バージョン 5), 件数と種で推論する
make_bundle(
    "bundles/gen", spec, None, weights, form="vector",
    output_options={"shape": [16]},
    inputs={"x": {"source": "state"}, "t": {"source": "time"}},
    procedure={"name": "ddim", "steps": 50, "seed": 0},
)
result = infer("bundles/gen", {"count": 8, "seed": 1})   # 同じ件数と種なら同じ出力

# 表を作る拡散のモデル. 列のエンコード (ML-Quest の雛形の table_columns.json) を
# 推論パッケージにコピーし (バージョン 7), 件数と種から列の名前と型のある表を返す
make_bundle(
    "bundles/rows", spec, None, run_dir, form="table",
    output_options={"columns": f"{run_dir}/table_columns.json"},
    inputs={"x": {"source": "state"}, "t": {"source": "time"}},
    procedure={"name": "ddim", "steps": 50, "seed": 0},
)
rows = predict("bundles/rows", {"count": 100, "seed": 0})   # sample, seed, status, reason と表の列

# CTC の文字起こしのモデル (wav2vec2 など). 手順は持たず, 出力の設定に
# ML-EDA の正解の文の手順の state.blank (空白の番号) を書くと, 縮めてから文にする
make_bundle(
    "bundles/ctc", spec, "outputs/dataset", weights, form="text",
    output_options={"blank": 0},
)

# 音声の中の時間の区間 (話している区間など) を出すモデル. 出力は刻みごとの
# クラスの logits で, 出力の設定にクラスの名前と 1 刻みの秒を書く (バージョン 21)
make_bundle(
    "bundles/speech", spec, "outputs/dataset", weights, form="segments",
    output_options={"classes": ["speech"], "step": 0.02,
                    "threshold": 0.5, "min_seconds": 0.1},
)
rows = predict("bundles/speech", "new_sounds/")   # 1 行が 1 つの区間: item, start, end, label, score

# 音声のフォルダに区間の表 segments.csv があれば, 学習に使った件を外して
# 正解と比べた数も返す
result = infer("bundles/speech", "labeled_sounds/")
result["truth_metric"]   # metric, rows, learned, numerator, denominator, value, reason など

# 雑音を除くモデル. 出力は入力と同じ形の波形で, 出力の設定は無い (バージョン 22)
make_bundle("bundles/denoise", spec, "outputs/dataset", weights, form="audio")
result = infer("bundles/denoise", "noisy_sounds/")   # 正解の表があれば SI-SDR の平均も
write_result(result, "outputs/denoised")   # artifacts/000000.wav, ...
```

CTC の出力の縮め方 (続く同じ番号を 1 つにし, 空白の番号を除く) は `ctc_collapse(ids, blank)` で, 学習のスクリプトも同じ関数を使う. `make_bundle` は, レシピの正解の文の手順の `state.decoding` が `ctc` なら `blank` が `state.blank` と同じかを確かめ, `ctc` でないのに `blank` があれば止める. 既製の tokenizer で番号を文に戻す `pretrained_text(ids, tokenizer, start=0, eos=None, blank=None)` は tokenizer の縮め方を効かせないので, 正解の文は `blank` を渡さずに戻せば縮まない.

時間の区間 (`segments`) では, 刻みごとの logits をシグモイドで確率にし, クラスごとに `threshold` 以上の刻みが続く所を区間にする. `min_seconds` より短い隙間を埋めてから, `min_seconds` より短い区間を除き, 秒に戻す (`threshold` と `min_seconds` は省くと 0.5 と 0.1). 予測の表は 1 行が 1 つの区間で, 区間の無い件と予測しなかった件も, 区間の列が空の 1 行で残る. 結論は件数, 区間の数, 区間の無い件の数, クラスごとの秒の合計を返す. 学習のスクリプトも同じ関数を使う: 1 件の logits を区間に戻す `segments_from_logits(logits, classes, step, threshold=0.5, min_seconds=0.1)`, 件ごとの誤った秒と正解の区間の秒を返す `segment_error(predictions, targets)` (全体の値は分子の和を分母の和で割る), クラスごとの秒の合計を返す `segment_seconds(segments, classes=None)`. どれもクラスごとに区間で数え, 同じクラスの重なる区間は 1 つにつないで数える (DESIGN の「役割と出力の形」と「1 件ごとの数と学習しない相手」).

音声 (`audio`) では, 1 件ごとの出力の波形を `output` に, その秒を `seconds` に入れる. 結論は件数と出力の音声の秒の合計を返し, 結果の `output_rate` に出力の音声のサンプリング周波数 (レシピの `resample` の値) を入れる. 書き出すと, 1 件ごとに `artifacts/` に 16 bit の wav を書く (結果の形のバージョン 6). 学習のスクリプトも同じ関数で数える: 1 件ごとの SI-SDR (dB. 大きいほど正解に近い) を返す `si_sdr(estimates, targets)`.

データセットから作った文, 時間の区間, 音声の推論パッケージでは, `infer` の結果に `truth_metric` が入る. 渡したデータに正解 (音声と画像のフォルダの `metadata.csv` の文の列, 音声のフォルダの区間の表 `segments.csv`, 音声のフォルダの `metadata.csv` が指す正解の音声) があれば, 予測を正解と比べた数を返す. 比べ方は学習のスクリプトと同じにする. 文は, 正解の文を正解の文の手順で番号にしてから文に戻し, `text_errors` で比べる. 区間は, 正解の区間をそろえた秒で切ってから `segment_error` で比べる. 音声は, 正解の音声を ML-EDA の `align_target_audio` で入力と同じ形にそろえてから `si_sdr` で比べる. どれも分子の和を分母の和で割る (音声は SI-SDR の平均). 予測できなかった件, 正解の無い件, 学習に使った件 (予測の表の `learned` の列) は外し, 外した件の数も返す. 正解が無いなどで比べられないときは, 値を空にし, 理由を `reason` に入れる. 予測の表から同じ数を求める関数は `truth_metric(bundle, prediction, source=None, options=None)` で, 音声では正解の音声を読むために推論に渡したデータも渡す (DESIGN の「渡したデータの正解と比べる」).

表の出力 (`table`) では, エンコードした行 (数値の列は標準化, カテゴリの列はワンホット) を元の値に戻す. 数値の列は 値 × `std` + `mean` で戻し (整数の列は丸める), カテゴリの列は区間の中で値が最も大きいカテゴリに戻す (DESIGN の「表の出力のノイズだけの推論パッケージ」). 結果は配列が無いので, 書き出すのは `predictions.csv` だけ.

繰り返しの手順 (`ddim`, `euler`, `greedy`, `sample`) と学習済みの重みの置き方は, DESIGN の「繰り返しの手順」と「学習済みの重みの置き方」にある. 学習済みの重みは, 再配布できるものだけを推論パッケージにコピーする. これは, モデルの定義の最上位のノードにも, 部分モデル (`subgraphs`) の中のノードにも当てはまる. 再配布できないものは, 出どころから読んで hash で確認する. 次の重みは, 注意を付けて推論パッケージに残す: 外部の重みを重ねたもの, 学習で変わったもの, ライセンスかリビジョンを読めなかったもの (DESIGN の「学習済みの重みの置き方」). 部分モデルの中のノードの情報を `pretrained` で渡すときは, `block.inner.fc` のように外側のノードの名前とつなぐ. 研究で自作した部品を使う推論パッケージは, 読み込む前に `ml_inference.register_units(["my_lab.units"])` で部品を登録する (ML-Provide では, 起動時の `--units` か `ML_PROVIDE_UNITS` で登録する. DESIGN の「自作の部品」).

### 領域と点群 (ML-EDA のバージョン 2 と 3 のデータセット. 推論パッケージのバージョン 4)

ML-EDA のバージョン 2 と 3 のデータセット (画像と領域の対, 撮影と点群の対) で学習した重みからも, 推論パッケージを作れる. バージョン 2 には前処理のレシピが無い. そこで, 学習スクリプトが 1 件ごとにした処理 (画像を 0 から 1 にする, 深度から点に戻して決まった数を選ぶ) を, `items` で推論パッケージに書く. 出力は, 領域ならデータセットと同じ領域の値で返し, 点群なら元の撮影の座標 (正規化の平行移動を戻したもの) で返す. バージョン 3 のデータセットは, 書き出しのときに中身の処理 (画像の大きさをそろえるなど) をかけたもの. その推論パッケージでは, 元の画像や撮影にも同じ処理をかけてから推論する. 元の画像の領域は, 件ごとに元の画像の大きさに戻して返す (最も近い画素の値を使う). データセットのディレクトリの件は, データセットの大きさのまま返す.

```python
from ml_inference import infer, make_bundle, write_result

# 画像と領域. 扱い方とクラスはデータセットから決まる
make_bundle("bundles/seg", "models/unet.yaml", "outputs/masks", "outputs/seg/2026-11-21/10-00-00")

# 撮影と点群. 選ぶ点の数と乱数の種は学習のスクリプトと同じものを書く
make_bundle(
    "bundles/shape", "models/points.yaml", "outputs/clouds", run_dir,
    items={"options": {"points": 512, "target_points": 1024, "seed": 1}},
)

# バージョン 2 か 3 のデータセットか, 元の画像や撮影のディレクトリを推論する
result = infer("bundles/shape", "new_captures/")
write_result(result, "results/shape")   # 点群は artifacts/000000.npy など
```

推論パッケージを作る前に, データセットの項目と `items` の既定を見るには `describe_items("outputs/clouds")` を使う (推論パッケージを作れないデータセットでは, `problem` に理由が入る). 点を選ぶ入力の項目の種類は `POINT_KINDS` にある.

推論パッケージを作るときに, 検証用の分割で IoU (領域) か Chamfer 距離 (点群) を求め, 実験で監視した指標 (`valid/iou` か `valid/miou`, `valid/chamfer`) と比べる (DESIGN の「バージョン 2 のデータセットの推論パッケージ」).

### 学習しない既製のモデル (推論パッケージのバージョン 6)

ライブラリの学習済みの重みを, 学習せずにそのまま使う推論パッケージも作れる. 今は torchvision の画像分類に対応する (ML-ModelControl の追加の依存 `torchvision` で入れる). クラス名の表と前処理 (大きさの変更, 切り出し, 正規化) は, 重みの説明から推論パッケージに書く. 重みはコピーせず, 名前 (バージョン) と hash で固定する. 重みは初回に自動でダウンロードするか, ユーザーが PyTorch の保存場所 (`torch.hub.get_dir()` の `checkpoints`) に置く. 置くファイルは, 信頼できるものだけにする (torchvision が hash の照合の前に読み込むため).

```python
from ml_inference import describe_bundle, infer, make_ready_bundle, predict

make_ready_bundle("bundles/resnet18", "resnet18", "IMAGENET1K_V1")
description = describe_bundle("bundles/resnet18")
len(description["classes"])            # 1000 (tench, goldfish, ...)
description["ready"]["license"]        # ライセンスの警告 (torchvision は unknown)
description["licenses"]                # 重みごとの分からない理由, 確認の手順, クレジット
result = infer("bundles/resnet18", "photos/")   # prediction は種類の名前

# 分類の最後の層の手前の出力 (埋め込み) を返す推論パッケージ. output に (512,) の配列
make_ready_bundle("bundles/resnet18_embedding", "resnet18", "IMAGENET1K_V1",
                  form="vector")
frame = predict("bundles/resnet18_embedding", "photos/")
```

### ユーザーごとにアイテムを並べる (推論パッケージのバージョン 8)

ランキングの実験 (重み `final_model.pt`, 定義 `model_spec.yaml`, ユーザーとアイテムの番号の表 `rank_index.json`) から推論パッケージを作る. モデルの入力は, ユーザーとアイテムの番号のワンホット `user` と `item`. 出力は, 点数 `score` と, 埋め込み `user_embedding`, `item_embedding`. 作るときに全てのアイテムの埋め込みを索引にし, 点数が埋め込みの内積の定数倍であることを確認する.

```python
import pandas as pd
from ml_inference import infer, make_rank_bundle, predict, rank_metrics

# k と列の名前は問題の設定 (ML-Quest の受け渡し) の rank から
make_rank_bundle("bundles/shop", "outputs/shop/run", k=10,
                 columns={"user": "member", "item": "item_id",
                          "reaction": "qty"})

# ユーザーごとの上位 10 件 (user, status, reason, rank, item, score の表)
seen = pd.read_csv("reactions.csv")             # 前に反応したアイテムを除くとき
frame = predict("bundles/shop", ["m001", "m002", "m999"], seen=seen)
# m999 は番号の表に無いので status が skipped (理由付き)

result = infer("bundles/shop", ["m001", "m002"], k=5)
result["sentences"]   # ['ユーザー 2 人のうち 2 人に、上位 5 件のアイテムを並べた。']

# 後の反応で確認する (前の反応は正解から除く)
rank_metrics("bundles/shop", frame, truth=pd.read_csv("later.csv"),
             seen=seen)  # {'users': ..., 'k': 10, 'recall_at_k': ..., 'ndcg': ...}
```

### 行をグループに割り当てる (推論パッケージのバージョン 9 と 16)

グループ分けの実験から推論パッケージを作る. 使う成果物は, 重み `final_model.pt`, 定義 `model_spec.yaml`, 列のエンコードとグループの中心 `group_centers.json`, グループの割り当て `group_assignments.csv`, グループの安定性とグループの要約 `evaluations/group_stability.json`, `evaluations/group_summary.json`. モデルの入力はエンコードした行の特徴 `x`, 出力は埋め込み `embedding`. 学習に使った表を渡すと, 行を割り当て直して実験の割り当てと比べる. そのうえで, グループごとに学習の行の距離の 99 % 点を求め, グループの中心から遠い行の上限として持つ推論パッケージ (バージョン 16) になる. 上限より遠い行 (学習のときに無かった種類の行) には, `far` の目印が付く. 表を渡さずに作った推論パッケージ (バージョン 9) は, 目印を付けない.

```python
from ml_inference import (
    group_far, group_representatives, group_summary, infer,
    make_group_bundle, predict
)

make_group_bundle("bundles/customers", "outputs/group_4/run",
                  data="data/customers.csv")

# 行ごとのグループ (元の列と status, reason, group, distance, far の表)
frame = predict("bundles/customers", "new_customers.csv")
group_far("bundles/customers", frame)   # 学習のときより遠い行の件数 (全体とグループごと) とグループごとの上限
group_summary("bundles/customers", frame)   # グループごとの行の数, 割合, 安定性と列の要約 (最後は「全体」)
group_representatives("bundles/customers", frame, count=5)   # グループごとに中心に近い行 (行の位置, 距離, グループを作る列の値) を 5 件まで

result = infer("bundles/customers", "new_customers.csv")
result["sentences"]   # ['500 行のうち 500 行を 4 個のグループに割り当てた', 'グループ 0 ...', '3 行はグループの中心から学習のときより遠い ...', '学習のグループの安定性 ...']
result["summary"]["representatives"]   # グループごとの代表の行 (既定の 3 件. グループの要約 result["summary"]["groups"] と並ぶ)
```

### 写真を既製のモデルの埋め込みでグループに分ける (推論パッケージのバージョン 10 と 17)

学習しない torchvision の画像分類モデルの埋め込み (分類の最終層の手前の出力) で, 写真をグループに分ける推論パッケージも作れる. グループの中心, 割り当て, グループの安定性と要約は, ML-Quest のグループ分けの雛形が成果物のディレクトリに書く. このとき `group_centers.json` は, 列のエンコードの代わりに, 既製のモデルの名前と重みの hash がある. 推論パッケージは重みをコピーせず, 出どころから読んで hash で確認する. グループに分けた写真を渡すと, 行のグループ分けと同じく, 遠い写真の上限がある推論パッケージ (バージョン 17) になる.

```python
from ml_inference import group_representatives, make_group_bundle, predict

# 雛形の成果物と, グループに分けた写真 (割り当て直して比べ, 遠さの上限を求める)
make_group_bundle("bundles/products", "outputs/grouping",
                  data="data/photos")

# 写真ごとのグループ (path, width, height などと status, reason, group, distance, far の表)
frame = predict("bundles/products", "new_photos/")
group_representatives("bundles/products", frame)   # グループごとに中心に近い写真 (path, width, height)
```

### 異常スコアが高い行を人の確認に回す (推論パッケージのバージョン 11)

異常検知の実験から推論パッケージを作る. 使う成果物は, 異常スコアの決め方 `anomaly_scorer.json`, 前処理のレシピのコピー `anomaly_recipe.yaml`, 行ごとの異常スコア `anomaly_scores.csv` (オートエンコーダーの場合は, 重み `final_model.pt` と定義 `model_spec.yaml` も). 学習に使った元の表を渡すと, 推論パッケージで出した異常スコアを実験の異常スコアと比べる. 人の確認に回す行は, 確率のしきい値ではなく, 異常スコアの高い順に, 人が確認できる件数の上限 (`capacity`) まで選ぶ.

```python
from ml_inference import (
    infer, make_anomaly_bundle, read_reviews, record_review, write_result
)

make_anomaly_bundle("bundles/sensors", "outputs/anomaly/run",
                    data="data/readings.csv")

# 行ごとの異常スコア (元の列と status, reason, score, rank, column, column_share) と,
# 上位 20 件を人の確認に回す列 action
result = infer("bundles/sensors", "new_readings.csv",
               decision={"type": "triage", "capacity": 20})
result["decision"]["sentences"]   # ['異常スコアの高い順に 20 件を人の確認に回す ...', ...]
write_result(result, "results/sensors")

# 人が確認した結果を 1 件ずつ足し, 読み込み直す
record_review("results/sensors", "r0042", "anomaly", "山田")
read_reviews("results/sensors")   # id, judgment, reviewer, reviewed_at の表
```

### 効果の高い順に配る (推論パッケージのバージョン 12 と 18)

効果の見積もりの実験から推論パッケージを作る. 使う成果物は, 効果の決め方 `uplift_estimator.json`, 前処理のレシピのコピー `uplift_recipe.yaml`, 行ごとの効果 `uplift_effects.csv`, 重み `final_model.pt`, 定義 `model_spec.yaml`. 効果の決め方が処置群と対照群の 2 つの予測 (`t_learner`) なら, バージョン 12 で書く. 処置の列を入力の最後に足した 1 つの予測 (`s_learner`) なら, バージョン 18 で書く. `s_learner` では, 処置の列を 1 にした予測と 0 にした予測の差を効果とする. 学習に使った元の表を渡すと, 推論パッケージで出した効果を実験の効果と比べる. 配る相手は, 損得のしきい値ではなく, 効果の高い順に配る数の上限 (`budget`) まで選ぶ (効果が 0 以下の行には配らない). 効果は, 無作為に配った記録を前提にした見積もりである. そのため, 実際に配った効果は, 配る相手を無作為に分けた試験で確認する.

```python
from ml_inference import (
    describe_bundle, infer, make_uplift_bundle, write_result
)

make_uplift_bundle("bundles/coupons", "outputs/purchased_uplift/run",
                   data="data/coupons.csv")

# 行ごとの効果 (元の列と status, reason, effect, treated, control, rank) と,
# 効果の上位から 500 件に配る列 action
result = infer("bundles/coupons", "customers.csv",
               decision={"type": "treat", "budget": 500})
result["summary"]["evaluations"]  # 実験の Qini 係数と上位 K 割の効果の差
result["decision"]["sentences"]   # [前提の文, ..., '効果の高い順に 500 件に配る ...', ...]
describe_bundle("bundles/coupons")["uplift"]["curves"]   # 実験の Qini の曲線 (分割ごとの rows, fraction, qini, random)
write_result(result, "results/coupons")
```

### 上限の中で利益が最も大きい値段を選ぶ (推論パッケージのバージョン 13)

値段の変更を判断する実験から推論パッケージを作る. 使う成果物は, 値段の決め方 `price_estimator.json`, 前処理のレシピのコピー `price_recipe.yaml`, 商品ごとに選んだ値段 `price_choices.csv`, 重み `final_model.pt`, 定義 `model_spec.yaml`. 学習に使った元の表を渡すと, 推論パッケージで選んだ値段を実験で選んだ値段と比べる. 推論では, 新しい行の値段の列を今の値段とする. そして候補 (`candidates`. 今の値段に対する変更の割合で, 0 を含む) のうち, 変更幅の上限 (`max_change`. ガードレール指標なので省略できない) の中で, 見込みの利益が最も大きい値段を選ぶ. 利益が同じなら, 今の値段に近い候補を選ぶ. 原価の列が無ければ, 売上で選ぶ. 販売数は, 試しに値段を変えた記録を前提にした予測である. そのため, 選んだ値段の利益は, 値段を変える試験で確認する.

```python
from ml_inference import infer, make_price_bundle, write_result

make_price_bundle("bundles/prices", "outputs/units_price/run",
                  data="data/sales.csv")

# 行ごとの今の値段での販売数と弾力性 (元の列と status, reason, current_price,
# cost, units, current_profit, elasticity) と, 選んだ値段の列 action, change,
# price, price_units, profit
result = infer("bundles/prices", "products.csv",
               decision={"type": "price",
                         "candidates": [-0.1, -0.05, 0, 0.05, 0.1],
                         "max_change": 0.1})
result["summary"]["evaluations"]  # 実験の誤差, 弾力性, 見込みの利益の差と比
result["decision"]["summary"]     # 値段を変える行の数, 見込みの利益の和, 差, 比
result["decision"]["sentences"]   # [前提の文, ..., 'n 行のうち x 行の値段を変える ...', ...]
write_result(result, "results/prices")
```

### 先の需要の分位点から発注数を決める (推論パッケージのバージョン 14)

需要の予測と発注の実験から推論パッケージを作る. 使う成果物は, 需要の決め方 `demand_estimator.json`, 前処理のレシピのコピー `demand_recipe.yaml`, 発注数の表 `demand_orders.csv`, 重み `final_model.pt`, 定義 `model_spec.yaml`. 学習に使った元の日ごとの記録の表を渡すと, 推論パッケージで決めた発注数を実験の発注数と比べる. 推論では, 渡した日ごとの記録の表で, 商品ごとに最も遅い日を発注日とする (その日の販売数は空でよい). そして, 予測期間の需要の分位点を予測する. 発注数は, 次のように決める. まず, 水準 τ = 品切れの損 / (品切れの損 + 売れ残りの損) の分位点を求める (学んだ水準の間は直線で補間し, 範囲の外は端の水準を使う). そこから在庫の数を引き, 整数にして 0 から上限 (`max_order`. ガードレール指標なので省略できない) の間に収める. 見込みの損は, 予測した分位点の分布から計算したものである. 実際の損は, 発注の後の販売数で確認する.

```python
from ml_inference import infer, make_demand_bundle, write_result

make_demand_bundle("bundles/orders", "outputs/units_demand/run",
                   data="data/daily.csv")

# 商品ごとの発注を決める日の行 (元の列と status, reason, order_date,
# on_hand, previous_demand, prediction, q:<水準>) と, 発注の判断の列
# action, quantile, order, capped, expected_cost, baseline_order,
# baseline_cost
result = infer("bundles/orders", "daily.csv",
               decision={"type": "order", "shortage_cost": 3,
                         "holding_cost": 1, "max_order": 60})
result["summary"]["evaluations"]  # 実験の pinball loss と発注の損
result["decision"]["summary"]     # 発注する商品の数, 発注の数の和, 見込みの損, 前の期間との比べ
result["decision"]["sentences"]   # [前提の文, ..., 'n 商品のうち x 商品で発注する ...', ...]
write_result(result, "results/orders")
```

### クエリの写真に近い写真を返す (推論パッケージのバージョン 15)

似た写真を探す雛形の成果物から推論パッケージを作る. 使う成果物は, 埋め込みを作った既製のモデルと索引の写真の並び `search_index.json`, 索引の埋め込み `search_embeddings.npy`, 検証用のクエリでの評価 `evaluations/search_valid.json` (写真に種類がある場合). 索引の埋め込みを推論パッケージに持つので, 推論のときに索引の写真を埋め込み直さない. 推論では, クエリの写真を 1 枚ずつ既製のモデルで埋め込み, 索引の写真とのコサイン類似度が高い順に上位 K 件を返す (クエリと中身が同じ索引の写真は除く). クエリ 1 件ごとの待ち時間を測り, 上限 (`max_latency_ms`. ガードレール指標) を超えたクエリの数を通知する.

```python
from ml_inference import infer, make_search_bundle, write_result

make_search_bundle("bundles/similar", "outputs/similar/artifacts")

# クエリと順位ごとの行 (画像の読み込みの表の列と status, reason, rank,
# item, label, similarity, latency_ms) と, 検索の判断の列 action
result = infer("bundles/similar", "queries/",
               decision={"type": "search", "k": 5})
result["summary"]["latency"]      # 待ち時間の中央値と最大 (ms)
result["summary"]["evaluation"]   # 雛形の Recall@K と NDCG@K と比べる相手との差
result["sentences"]               # ['クエリの写真 n 枚のうち m 枚に, 索引の写真 N 枚から近い順に上位 5 件を並べた', ...]
write_result(result, "results/similar")
```

### 何期も先を予測する

目的変数の過去の値の列 (lag) を作る推論パッケージでは, `forecast` で先の行を予測できる. 目的変数を空にした先の行を足して渡すと, 系列ごとに, 予測した値を次の入力に使いながら順に埋める.

```python
from ml_inference import forecast

# 過去の行 (売上あり) の後ろに, 先の 7 日の行 (売上は空, 気温と販促の予定は書く)
result = forecast("bundles/sales", "sales_with_next_week.csv")
print(result[result["step"].notna()][["date", "store", "step", "prediction"]])
```

`step` は何期先の予測かを表す (過去の行では空). 先の期ほど誤差が積み重なる. 先の行だけの結論が必要な場合は, `infer(..., forecast=True)` を使う.

### どの列が予測を動かしているか

```python
from ml_inference import explain

result = explain("bundles/sales", "new_sales.csv")
for item in result["columns"]:
    print(item["column"], item["effect"])   # 重要度の大きい順
# sales (過去の値) 123262, store 117509, date 99698, temperature 40959, promo 33882
```

列を 1 つずつ行の間で並べ替えて推論し直し, 予測の変化の平均をその列の重要度とする (表と時系列の推論パッケージだけ. DESIGN の「列の重要度」).

1 行ごとの理由は `explain_rows` で求める. 予測の表に, 列ごとの重要度 (`effect:<列>`. 正ならその行の値が予測を上げた) と, 重要度の大きい 3 列を並べた文 (`reason`) を足して返す.

```python
from ml_inference import explain_rows

rows = explain_rows("bundles/sales", "new_sales.csv")
print(rows["frame"]["reason"][0])
# 例: promo (+210), temperature (-35.2), store (+12.1)
```

### 予測から意思決定へ

予測を出して終わりにせず, 次の行動と, その行動の見込みの利益と損を出す. 損得と制約は課題によって決まる値で, データからは出てこない (例えば, 店なら廃棄の損, 研究なら 1 件の処理時間, ゲームなら続けて遊ぶ時間). そのため, 値を書いて渡す. 画面の ML-Provide では, 問題の設定 (ML-Quest) をつなぐと, その値が既定になる.

```python
from ml_inference import backtest, infer

# 量を決める: 欠品の損が売れ残りの 3 倍なら, 予測誤差の 75 % の点まで置く
decision = {"type": "quantity", "under_cost": 3, "over_cost": 1, "stock": "在庫"}
result = infer("bundles/sales", "next_week.csv", decision=decision)
print("\n".join(result["decision"]["sentences"] + result["decision"]["notes"]))
# 足りない損 3 と余る損 1, 予測誤差の記録が正しいとすれば, 損が最も小さいのは sales の予測誤差の 75 % の点まで置くこと
# 120 行のうち 85 行に, 合計 3,240 を足す
# ...
# 予測誤差は検証用の分割で測った. 75 % の点を, テスト用の分割の実際の値が下回ったのは 66 % (予測誤差を小さく見積もっている. 量は少なめ)

# 過去のデータで, この方針なら実際にどれだけの損だったかを比べる
print(backtest("bundles/sales", "last_month.csv", decision)["sentences"])
```

| 型 | 使いどころ | 書くこと |
| --- | --- | --- |
| `quantity` | 補充, 仕入れ, 人員 | `under_cost`, `over_cost` (1 単位あたりの不足の損と余剰の損), `stock` (今ある量), `step` (刻み) |
| `select` | 引き止め, 営業先, 点検 | `positive`, `value` (当たり 1 件の価値), `cost` (行動の費用), `effect` (行動で防げる割合. 仮定の値), `effect_kind` (`uplift` なら, `effect` は 行動したとき − しないときの当たりの確率), `effect_goal` (`uplift` の向き. `reduce` か `raise`), `budget` か `budget_cost` |
| `triage` | 人の確認, 再検査 | `positive`, `miss_cost` (見逃しの損), `false_alarm_cost` (誤検知の損), `capacity` (確認できる件数) |

今のやり方 (`current`) は, 列の名前で指すか, 問題の設定 (ML-Quest) と同じ決まりで書く. 決まりで書いた場合は, バックテストが行ごとの値を作って比べる (`current_from_baseline` で, その列だけを作ることもできる. DESIGN の「今のやり方を決まりで書く」).

```python
import pandas as pd
from ml_inference import backtest, current_from_baseline

# 今のやり方: 同じ店の 7 日前と同じ量を置く (問題の設定の action.current と同じ形)
rule = {"type": "lag", "periods": 7, "time": "date", "by": ["store"]}
decision = {"type": "quantity", "under_cost": 3, "over_cost": 1, "current": rule}
print(backtest("bundles/sales", "last_month.csv", decision)["sentences"])

frame = pd.read_csv("last_month.csv")
now = current_from_baseline(frame, rule, target="sales")   # 行ごとの今のやり方の量
```

ガードレール指標 (引き換えに悪化させてはならない指標. 問題の設定の受け渡しの `guard`) は, バックテストで数えられる. 型ごとに数えられる量 (`GUARD_COUNTS`) のどれを指すかを `counted` に書いて渡すと, バックテストがこの方針の行動で数え, 決めた線を守れたかと並べて示す. どれも指していなければ, 「過去のデータでは数えられない. 課題の場で数える」と並べる (DESIGN の「ガードレール指標を数える」).

```python
from ml_inference import GUARD_COUNTS, backtest

print(list(GUARD_COUNTS["quantity"]))   # ['shortage_rate', 'shortage', 'surplus']
# decision は上の例の量の決め方
guard = {"name": "欠品の割合", "unit": None, "better": "lower", "line": 0.1,
         "measure": "棚が空いた日を数える", "counted": "shortage_rate"}
result = backtest("bundles/sales", "last_month.csv", decision, guard=guard)
print(result["guard"]["value"], result["guard"]["kept"])
```

損得の値は, 数か, 予測の表の列の名前で渡す. 出す文は「書いた損得と予測誤差の記録が正しいとすれば」という前提を先に述べるので, 実際の差は `backtest` で確認する. 価格の最適化は, ここでは扱わない (DESIGN の「意思決定」).

選ぶ型 (`select`) と振り分ける型 (`triage`) は, 確率を額面どおりに使う. 分類の確率がずれている推論パッケージ (説明の `uncertainty.ece` が大きいもの) は, 作るときに検証用の分割で確率を補正できる (`make_bundle(..., calibrate="platt")` か `"isotonic"`). 補正の前と後のずれは, `calibrate.before` と `calibrate.after` に残る. 予測と意思決定は, 補正した確率を使う (DESIGN の「確率の補正」).

新しい実績が貯まったら, その実績で予測誤差を測り直し, 推論パッケージに反映する (`restore_uncertainty` で元に戻せる). 何期も先の量では, `horizon` で期ごとの予測誤差も測る. 店やアイテムごとに予測誤差が違うなら, `groups` で行の種類ごとの予測誤差も測る. 確率の補正はやり直さない (やり直すには, 推論パッケージを作り直す. DESIGN の「予測誤差の測り直し」).

```python
from ml_inference import remeasure

result = remeasure("bundles/sales", "last_month.csv")
print(result["sentences"])
# ['今の記録の 80 % の幅は, 渡した実績の 606 行の 72 % を覆った (90 % の幅は 83 %). 予測誤差を小さく見積もっていた', '測り直した予測誤差の 80 % の幅は, 予測の 0.87 倍から 1.14 倍 (606 行で測った)']
```

### 強化学習の方策に安全上の制約を当てる

ML-Found が書き出した方策パッケージ (`policy/`) を読み, 観測から行動を返す. 安全上の制約を当てた結果 (`ok`, `clipped`, `fallback`, `stop`, `handover`) も返す. モデルは, 方策パッケージにコピーしたモデルの定義 (`metadata.model.spec`) から組み立てるか, 同じ組み立てのモデルを渡す (DESIGN の「方策パッケージ」).

```python
from ml_inference import load_policy

policy = load_policy("outputs/cartpole/policy")
policy.act([0.01, -0.2, 0.03, 0.1])
# {"action": 1, "status": "ok", "reasons": []}
policy.act([2.5, 0.0, 0.0, 0.0])
# {"action": None, "status": "handover", "reasons": ["観測の要素 0 が範囲の外 (2.5)"]}
```

### 画面で試す見本の推論パッケージ

表か文のデータのファイルと ML-EDA のレシピから, 小さなモデルをその場で学習して推論パッケージを作る (操作を試すためのもので, 課題に使うモデルではない. DESIGN の「見本の推論パッケージ」).

```python
from ml_inference import make_sample_bundle

recipe = {"target": "label", "task": "classification", "steps": [],
          "split": {"method": "stratified", "valid": 0.2, "seed": 0}}
make_sample_bundle("bundles/sample", "train.csv", recipe,
                   conclusion={"min_confidence": 0.8})
```

## 文書

- [docs/DESIGN.md](docs/DESIGN.md): 今の設計と決まり, 他のリポジトリとの約束 (推論パッケージの形, 結果の形, バージョン)
- [CODING_STYLE.md](CODING_STYLE.md): コードの書き方
- [CLAUDE.md](CLAUDE.md): このリポジトリで作業するときの方針

## ライセンス

MIT

# ML-Inference

「機械学習を全て GUI 上で行う」うちの「推論」の段階を担当するライブラリ. 学習したモデルで新しいデータを推論し, 予測から結論と意思決定の材料を出す. 画面のアプリは [ML-Provide](https://github.com/victor-von-pooh/ML-Provide).

## できること

- **推論パッケージを作る**: モデルの定義, 学習した重み, 前処理を 1 つのディレクトリにまとめる. 作るときに見本を推論し, 検証用の分割の評価を実験の記録と比べる. Hugging Face の公開のモデルを調整したときは, そのモデルの設定も写す. 重みも全て写した推論パッケージは, 配布元に届かない PC でも使える
- **予測する**: 新しいデータに学習のときと同じ前処理をかけて推論する. 表, 時系列, 文, 画像, 点群, 音声, 数値の配列を扱う. 写真と説明文と値段の列のように, 1 件に種類の違う材料が 2 つ以上あるデータも扱う. 電波や光の波のような複素数の配列は, 予測も正解との誤差も複素数のまま求める. 予測できない行は理由を付けて飛ばす
- **結論を出す**: 信頼度の低い予測の保留や値の区分など, 決めた基準で予測をまとめ, 全体の様子を日本語の文で返す
- **意思決定の材料を出す**: 予測から次の行動を決め, 見込みの得と損を出す. その方針を過去のデータで確かめられる
- **先の予測と予測の理由**: 予測した値を次の入力に使って何期も先まで予測する. どの列が予測を動かしているかも求める
- **式でつないだモデルを使う**: 画像を縮めて戻す `G(E(image))` のように, 学習したモデルを式でつないだ値を, 新しいデータで求める. 縮めた数の並びだけ, 元の画像との差の大きさだけを求めることもできる. 渡した件どうしで計算する式は, 全ての件を一度に計算し, 渡す件で答えが変わることを伝える. ほかの式は, 1 件の計算の大きさから 1 回に計算する件数を決めるので, 場面を学んだモデルに何十もの向きの写真を描かせても, メモリが足りなくなりにくい. 場所と時刻から温度を返す `u(x, t)` のような座標の式は, 値を知りたい座標の表 (CSV など) を渡すと, 答えの列を足して返す. 座標ごとに使う列を選べて (`options={"points": {"x": "位置"}}`), 学習した範囲の外の座標はその行に印を付ける. 面積と駅からの距離から家賃を返す `f(area, walk)` のような表の列の式は, 学習と同じ前処理をかけてから計算する. 新しい表には, 式が使う列だけがあればよい. ロボットの動きのように続けて記録した表から学習した式は, 今の 1 行だけでも計算できる. 直前の 3 行から先の 5 回分の行動をまとめて決める式なら, 前の行も一緒に渡す. 乱数から新しい画像を作る `G(normal(件数, 8))` のような式は, 作る件数と乱数の種 (`{"count": 8, "seed": 0}`) を渡す. 件数を増やしても, 前の件の答えは変わらない. アンテナで受けた電波から向きを求める `f(波)` のような式は, 新しく測ったデータ (表, .npy, .npz) を渡すと, 答えの列を足して返す. 列の名前が違う表は, 使う列を選べる (`options={"takes": {"波": ["a", "b"]}}`). 混ざった音を分けるモデルや, 小さい画像を大きくするモデルには, 本当の音や画像のファイルを渡せる. 押す前の写真と押す量から押した後の写真を作る式のように, 写真と数の両方を使うものには, 数を書いた表 (metadata.csv) を写真のフォルダに置いて渡す. 前と後の写真から間の動きを当てる式のように, 次の時刻の写真も使うものには, 続けて撮った写真と, 何回目の記録かの列を渡す. 文から写真を作る式のように, 写真に付けた文だけを使うものには, 文の列の表だけを渡せる. 学習で見た範囲の外の値は, 計算した上でその行に印を付ける. 橋の骨組みや道の網のような, 大きさの違うグラフを 1 枚ずつ学習した式には, 新しいグラフの頂点の表と辺の表を渡す. 頂点ごとの答えは頂点の表に, 辺ごとの答えは辺の表に, 渡した行の順のまま足す. 1 つの学習から, 使う値ごとの推論パッケージをまとめて作る (`make_formula_bundles`)
- **式で求めた音を聞く**: 1 つの音を 2 つの楽器に分ける式や, 雑音から音を作る式のように, 求めた値が音なら, 学習に使った音と同じサンプリング周波数の WAV に書き出す. 学習と違う周波数の音を渡すと, 高さの違う音として読んでしまうので, 理由を付けて飛ばす
- **調整した言語モデルに書かせる**: 問い合わせへの返事などを学習した言語モデルに, 新しい文 (1 つか, CSV の列) を渡すと, 返事の文を書く. 資料と質問のように 2 つ以上の列をつないで学習したモデルには, 同じ列の表をそのまま渡せる. 発言の並びを渡すと, その続きを書く. LoRA で調整したモデルは, 元の重みと足した重みを分けて持ち, 学習の後に書かせた文と同じ文になるかを, 作るときに何件か確かめる. 長さの上限で途中で切れた文には印を付ける (`make_language_bundle`)
- **ロボットの行動を出す**: 人の実演をまねるモデルが 1 度に出す, 何歩か先までの行動を, (件数, 歩数, 行動の数) の配列で返す (`actions_of`)
- **予測誤差の測り直し**: 新しい実績が貯まったら, その実績で予測誤差を測り直す
- **同じ評価のデータで測る**: 推論パッケージや今のやり方を決まったデータで測り, 1 件ごとの数を返す. 後から足したモデルも, 前のモデルと同じ件どうしで比べられる
- **評価に使う行を取り分ける**: 推論パッケージが学習に使っていない行を元のデータから取り分け, 残りの行と別の CSV に書く. 分類に使う画像や音声のフォルダからは, ファイルを 1 件ずつ 2 つのフォルダに分けて置く. 画像を塗り分けるモデルなら, 画像と正解の領域を組のまま分ける. 残りで次のモデルを学習すれば, 前のモデルと同じ行や画像で比べられる
- **評価に使う行に列を足す**: 列を足した新しいデータから同じ行を探し, 取り分けた評価の行に足した列の値を入れる. 新しい列を使うモデルも, 前のモデルと同じ行で比べられる. どの行かを決められない行と, 新しいモデルが学習に使った行は外し, 理由ごとの数を返す
- **新しい期間で測る**: 時刻の順に分けて学習し, 何期か先の数を予測するモデルは, 比べるモデルのどれも学習に使っていない, いちばん新しい期間で測る. 行を前もって取り分けなくても, データが増えてから学習し直したモデルと前のモデルを, 同じ予測どうしで比べられる. いつまでのデータで学習したかが分からなければ, 測らずに理由を返す
- 自分で学習したモデルのほかに, 既製のモデル, 強化学習の方策, ML-Quest の雛形が書き出す成果物 (ランキング, グループ分けなど) も推論できる

前処理には [ML-EDA](https://github.com/victor-von-pooh/ML-EDA) を, モデルの組み立てには [ML-ModelControl](https://github.com/victor-von-pooh/ML-ModelControl) を使い, [ML-Found](https://github.com/victor-von-pooh/ML-Found) で学習した重みを読む.

## どのアプリから使われるか

| 相手 | 使うこと |
| --- | --- |
| ML-Provide | 推論パッケージを作って確かめ, 新しいデータを推論して結論と意思決定の材料を画面に出す |
| 学習のスクリプト (ML-Quest が書き出す雛形) | 学習の後に, 実験のディレクトリの中に推論パッケージを作る |
| ML-Studio, ML-Dashboard | 分割や推論パッケージの種類などの名前を, 推論の段階と同じ言い方で画面に出す |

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

学習のスクリプトの最後で, 推論パッケージを作る. 学習のスクリプトが前処理の外でしたこと (目的の値の標準化など) は, ここで推論パッケージに書く.

```python
from pathlib import Path

from ml_inference import make_bundle

# 学習のスクリプトの最後 (fit の後)
info = make_bundle(
    Path(experiment.run_dir) / "inference",
    spec="models/regressor.yaml",
    dataset="outputs/dataset",                         # ML-EDA で書き出したデータセット
    weights=experiment.run_dir,                        # final_model.pt と run.json
    target_scale={"center": center, "scale": scale},   # 目的の値を標準化して学習した場合
)
experiment.logger.info(f"検証用の分割の評価: {info['check']}")
```

作った推論パッケージで新しいデータを推論し, 結論を出す. ML-Provide の画面からも同じことができる. 前処理で目的変数に対数変換や標準化をかけていても, 予測は元の単位で返す.

```python
from ml_inference import infer, write_result

result = infer("outputs/regressor/2026-11-16/10-00-00/inference", "new_sales.csv")
print("\n".join(result["sentences"]))
write_result(result, "results/sales")   # predictions.csv と result.yaml
```

引数と戻り値の細部は, 各関数の docstring にある.

## 文書

- [CODING_STYLE.md](CODING_STYLE.md): コードの書き方
- [CLAUDE.md](CLAUDE.md): このリポジトリで作業するときの方針

## ライセンス

MIT

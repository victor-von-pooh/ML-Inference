from dataclasses import dataclass, field, replace
import datetime as dt
import json
from pathlib import Path
import shutil
from typing import Any, Optional, Union
import warnings

import numpy as np
import pandas as pd
import torch
import yaml
from ml_eda import (
    DATASET_FORMAT_VERSION, GRAPHS_FORMAT_VERSION, ITEMS_FORMAT_VERSIONS,
    MATERIALS_FORMAT_VERSION, PLACEMENTS, Dataset, ItemDataset, load_dataset,
    load_items, model_inputs, readable_version
)
from ml_modelcontrol import build_model, dump_spec, load_spec

from ml_inference.arrays import (
    array_output, check_array_output, complex_sides
)
from ml_inference.calibrate import CALIBRATE_METHODS, check_calibrate
from ml_inference.conclude import check_rules, plain
from ml_inference.formula_beside import (
    column_key, column_tensors, is_all_columns, near_sources,
    needed_materials, takes_rows, write_used_learned
)
from ml_inference.formula_columns import (
    TABLE_KINDS, column_values, is_beside, is_columns, near_numbers,
    numbered_split
)
from ml_inference.formula_draws import is_draws
from ml_inference.formula_files import taken_files
from ml_inference.formula_kinds import told_columns, with_kinds
from ml_inference.formula_numbers import number_checks
from ml_inference.formula_points import COLUMN, is_points, sample_points
from ml_inference.formula_rows import (
    ROWS, NearRows, check_near, near_inputs
)
from ml_inference.formula_sounds import add_sounds, kept_sound
from ml_inference.formula_tables import (
    TABLES, check_tables, is_tabled, mixes_tables, sample_tables, tables_of
)
from ml_inference.formula_takes import (
    SAMPLE_FILE, TAKES, is_takes, run_sample, sample_takes
)
from ml_inference.formulas import (
    CHECKED_ITEMS, check_formula_bundle, check_formula_info, formula_fields,
    formula_seed, formula_version, mixes_items, mixes_made, refuse_options,
    run_weights, settle_places, used_state, value_item, whole_note
)
from ml_inference.hub_files import copy_hub_settings, has_hub_settings
from ml_inference.item_ranges import write_ranges
from ml_inference.items import (
    ITEM_FORMS, PREPARE_KINDS, check_items, check_point_count
)
from ml_inference.learned import (
    copy_table_learned, write_item_learned, write_learned
)
from ml_inference.pretrained_steps import (
    compare_sources, is_local, source_warnings
)
from ml_inference.procedures import PROCEDURES, get_procedure, option_names
from ml_inference.ready import (
    READY_FORMS, READY_LIBRARIES, ReadyEmbedding, check_head, check_ready,
    ready_license
)
from ml_inference.segments import check_segment_settings, segment_output
from ml_inference.sentences import inner
from ml_inference.tables import (
    check_table_columns, read_table_columns, table_width
)
from ml_inference.target_unit import (
    UNIT_RULE, restoring_changed, target_steps, unit_notes, unit_steps,
    unrestorable_steps
)
from ml_inference.texts import target_tokenizer_step
from ml_inference.units import check_units, is_formula
from ml_inference.weights import (
    INFO_KEYS, PLACES, external_records, layers_weights, place_weights,
    lookup_pretrained, node_items, node_keys, pin_spec, state_hash,
    unchecked_notes
)

# 推論の推論パッケージの形のバージョン (読める最も新しいバージョン. バージョン 1 のデータセットの推論パッケージは
# バージョン 3, バージョン 2 のデータセットの推論パッケージはバージョン 4, 雑音だけの推論パッケージはバージョン 5 (表の出力は
# バージョン 7), 学習済みのモデルの推論パッケージはバージョン 6, ランキングの推論パッケージはバージョン 8, 群分けの推論パッケージは
# バージョン 9, 学習済みの埋め込みの群分けの推論パッケージはバージョン 10, 異常の度合いの推論パッケージはバージョン 11,
# 効果の推論パッケージはバージョン 12, 値段の推論パッケージはバージョン 13, 需要の推論パッケージはバージョン 14, 検索の推論パッケージは
# バージョン 15 で書き, 群の中心から遠い行の上限を持つ群分けの推論パッケージはバージョン 16 (学習済みの埋め込みはバージョン 17), 処置の列を
# 入力に入れる効果の推論パッケージはバージョン 18 で書く. inputs.<名前>.row で 1 件の配列の行
# を選ぶ入力がある推論パッケージはバージョン 19 で書く. 学習済みのモデルの tokenizer で番号に
# した文と, 注意のマスクも書いた音声が当たる. 文の出力に CTC の空白の番号
# (output.blank) を持つ推論パッケージは, 行を選ぶ入力があってもバージョン 20 で書く.
# 出力の形が時間の区間 (segments) の推論パッケージは, 行を選ぶ入力があっても
# バージョン 21 で書く. 出力の形が音声 (audio) の推論パッケージは, 行を選ぶ入力が
# あってもバージョン 22 で書く. 出力の形が数値の配列 (array) の推論パッケージは
# バージョン 23 で書く. 入力データを 2 つ以上持つデータセットの推論パッケージは, 出力の
# 形や入力の行の選び方によらずバージョン 24 で書く. 入力か正解の配列が複素数の
# データセットの推論パッケージは, 入力データの数にもよらずバージョン 25 で書く.
# 式でつないだモデルの推論パッケージは, データセットによらずバージョン 26 で書く.
# 途中の名前に測った値を渡す式の推論パッケージだけは, バージョン 27 で書く.
# 渡した文の続きを書く言語モデルの推論パッケージは, バージョン 28 で書く.
# 前後の行の写真などの値を渡す式の推論パッケージだけは, バージョン 29 で書く.
# 2 つ以上の列をつないだ文の続きを書く言語モデルの推論パッケージだけは, バー
# ジョン 30 で書く.
# 1 件が表の何行かになる値を渡す式の推論パッケージは, バージョン 31 で書く)
BUNDLE_FORMAT_VERSION = 31
COLUMN_BUNDLE_VERSION = 3
ITEMS_BUNDLE_VERSION = 4
NOISE_BUNDLE_VERSION = 5
READY_BUNDLE_VERSION = 6
TABLE_BUNDLE_VERSION = 7
RANK_BUNDLE_VERSION = 8
GROUP_BUNDLE_VERSION = 9
READY_GROUP_BUNDLE_VERSION = 10
ANOMALY_BUNDLE_VERSION = 11
UPLIFT_BUNDLE_VERSION = 12
PRICE_BUNDLE_VERSION = 13
DEMAND_BUNDLE_VERSION = 14
SEARCH_BUNDLE_VERSION = 15
FAR_GROUP_BUNDLE_VERSION = 16
READY_FAR_GROUP_BUNDLE_VERSION = 17
SINGLE_UPLIFT_BUNDLE_VERSION = 18
ROW_BUNDLE_VERSION = 19
CTC_BUNDLE_VERSION = 20
SEGMENTS_BUNDLE_VERSION = 21
AUDIO_BUNDLE_VERSION = 22
ARRAY_BUNDLE_VERSION = 23

# 入力データを 2 つ以上持つデータセット (ML-EDA のバージョン 4) の推論パッケージの
# バージョン. 出力の形や行の選び方で番号を分けない (組み合わせの数だけ番号が
# 増えるため). 形ごとの決まりは, 入力データが 1 つのときの番号 (form_version) で見る
MATERIAL_BUNDLE_VERSION = 24

# 入力か正解の配列が複素数のデータセットの推論パッケージのバージョン. 複素数を
# 知らない古い読む側が, 虚部を捨てて予測せずに, 読めないバージョンとして止まる
# ように番号を分ける. 残りの決まりはバージョン 24 と同じ
COMPLEX_BUNDLE_VERSION = 25

# 式でつないだモデルの推論パッケージのバージョン. 渡した件どうしで計算する式を,
# 古い読む側が小分けに計算して違う答えを出さずに, 読めないバージョンとして
# 止まるように番号を分ける. 残りの決まりはバージョン 24 と 25 と同じ
FORMULA_BUNDLE_VERSION = 26

# 途中の名前に測った値を渡す式の推論パッケージのバージョン. 古い読む側が, 件数と
# 種を受け取る推論パッケージや, 学習と同じデータを渡す推論パッケージと読み違えず
# に, 読めないバージョンとして止まるように番号を分ける. 残りの決まりはバージョン
# 26 と同じ
TAKES_BUNDLE_VERSION = 27

# 渡した文の続きを書く, 言語モデルの推論パッケージのバージョン. LoRA で足した重
# みを知らない古い読む側が, 学習する前のモデルの文を返さずに, 読めないバージョン
# として止まるように番号を分ける
LANGUAGE_BUNDLE_VERSION = 28

# 前後の行の写真などの値を渡す式の推論パッケージのバージョン. 古い読む側が, 次の
# 行の写真の代わりに今の行の写真を渡して違う答えを出さずに, 読めないバージョンと
# して止まるように番号を分ける. 残りの決まりはバージョン 26 と同じ
NEAR_BUNDLE_VERSION = 29

# 2 つ以上の列をつないだ文の続きを書く, 言語モデルの推論パッケージのバージョ
# ン. 列が 1 つなら, 古い読む側でも読めるように, バージョン 28 のまま書く
JOINED_LANGUAGE_VERSION = 30

# 言語モデルの推論パッケージのバージョン
LANGUAGE_VERSIONS = (LANGUAGE_BUNDLE_VERSION, JOINED_LANGUAGE_VERSION)

# グラフの頂点と辺のように, 1 件が表の何行かになる値を渡す式の推論パッケージのバー
# ジョン. 古い読む側が, 頂点を 1 件とみなして小分けに計算し, つながりの違う答えを
# 出さずに, 読めないバージョンとして止まるように番号を分ける. 渡す表と, 同じ 1 件
# かを見分ける列は tables に書くので, ほかの表を渡す式を足しても番号は増やさない.
# 残りの決まりはバージョン 26 と同じ
TABLES_BUNDLE_VERSION = 31

# 式でつないだモデルの推論パッケージのバージョン (formula_version で選ぶ順)
FORMULA_VERSIONS = (FORMULA_BUNDLE_VERSION, TAKES_BUNDLE_VERSION,
                    NEAR_BUNDLE_VERSION, TABLES_BUNDLE_VERSION)

# 足した入力データを受ける入力を持てるバージョン (出力の形や行の決まりは, 入力データが 1 つ
# のときの番号で見る)
MIXED_VERSIONS = (MATERIAL_BUNDLE_VERSION, COMPLEX_BUNDLE_VERSION,
                  *FORMULA_VERSIONS)

# 学習済みのモデルの前処理 (ML-EDA の model_inputs の入力が持つキー) ごとの,
# 推論に必要なものの注意書きの主語, 述語, ファイルの呼び方
SOURCE_NOTES = {
    "tokenizer": ("文は学習済みのモデルの tokenizer", "番号にします", "tokenizer"),
    "feature_extractor": (
        "音声は学習済みのモデルの feature extractor", "特徴を取り出します",
        "feature extractor"
    ),
    "image_processor": (
        "画像は学習済みのモデルの image processor", "モデルに渡す画素の値にします",
        "image processor"
    ),
}

# 1 件の配列の行を入力ごとに分けるデータセットの, データの種類の呼び方
# (エラーの文に使う)
ROW_KIND_NAMES = {"text": "文", "audio": "音声"}

# 群分けの推論パッケージのバージョン (列の符号化か, 学習済みのモデルの埋め込み. 後ろの 2 つは群の
# 中心から遠い行の上限を持つバージョン)
GROUP_VERSIONS = (GROUP_BUNDLE_VERSION, READY_GROUP_BUNDLE_VERSION,
                  FAR_GROUP_BUNDLE_VERSION, READY_FAR_GROUP_BUNDLE_VERSION)

# 学習済みの埋め込みの群分けの推論パッケージのバージョン
READY_GROUP_VERSIONS = (READY_GROUP_BUNDLE_VERSION,
                        READY_FAR_GROUP_BUNDLE_VERSION)

# 群の中心から遠い行の上限を持つ群分けの推論パッケージのバージョン
FAR_GROUP_VERSIONS = (FAR_GROUP_BUNDLE_VERSION,
                      READY_FAR_GROUP_BUNDLE_VERSION)

# データセットを持たない推論パッケージのバージョン
DATASETLESS_VERSIONS = (
    NOISE_BUNDLE_VERSION, READY_BUNDLE_VERSION, TABLE_BUNDLE_VERSION,
    RANK_BUNDLE_VERSION, GROUP_BUNDLE_VERSION, READY_GROUP_BUNDLE_VERSION,
    ANOMALY_BUNDLE_VERSION, UPLIFT_BUNDLE_VERSION, PRICE_BUNDLE_VERSION,
    DEMAND_BUNDLE_VERSION, SEARCH_BUNDLE_VERSION, FAR_GROUP_BUNDLE_VERSION,
    READY_FAR_GROUP_BUNDLE_VERSION, SINGLE_UPLIFT_BUNDLE_VERSION,
    *FORMULA_VERSIONS, *LANGUAGE_VERSIONS
)

# 出力の形 ranking の推論パッケージのバージョン (ランキングの推論パッケージと検索の推論パッケージ)
RANKING_VERSIONS = (RANK_BUNDLE_VERSION, SEARCH_BUNDLE_VERSION)

# ready を持つ推論パッケージのバージョン (学習済みのモデル, 学習済みの埋め込みの群分け, 検索)
READY_VERSIONS = (READY_BUNDLE_VERSION, *READY_GROUP_VERSIONS,
                  SEARCH_BUNDLE_VERSION)

# 効果の推論パッケージのバージョン (2 つの予測 (t_learner) と, 処置の列を入力に入れる 1 つの
# 予測 (s_learner))
UPLIFT_VERSIONS = (UPLIFT_BUNDLE_VERSION, SINGLE_UPLIFT_BUNDLE_VERSION)

# 出力の形 effect の推論パッケージのバージョン (効果の推論パッケージと値段の推論パッケージ)
EFFECT_VERSIONS = (*UPLIFT_VERSIONS, PRICE_BUNDLE_VERSION)

# 1 件の配列の行を選ぶ入力を持てる推論パッケージのバージョン (行を選ぶ入力, CTC の
# 空白の番号, 時間の区間, 音声)
ROW_VERSIONS = (ROW_BUNDLE_VERSION, CTC_BUNDLE_VERSION,
                SEGMENTS_BUNDLE_VERSION, AUDIO_BUNDLE_VERSION)

# inference.yaml の一番上の項目
TOP_KEYS = (
    "format_version", "name", "created_at", "role", "output", "target",
    "procedure", "model", "inputs", "dataset", "run", "conclusion",
    "decision", "check", "uncertainty", "notes", "items", "ready",
    "calibrate", "rank", "group", "anomaly", "uplift", "price", "demand",
    "search", "language", TABLES
)

# 出力の扱い方
OUTPUT_KINDS = ("logits", "probabilities", "value")

# 役割 (ML-Quest の役割と同じ値)
ROLES = ("predict", "generate", "rank", "group", "effect")

# 出力の形と, 形ごとに使える出力の扱い方 (先頭が既定). 座標 (position) は
# 正解の列ごとの値を出すので, 読み方も値と同じ (正解の列が座標の成分)
FORM_KINDS = {
    "class": ("logits", "probabilities"),
    "value": ("value",),
    "distribution": ("value",),
    "mask": ("logits", "probabilities"),
    "point_cloud": ("value",),
    "vector": ("value",),
    "text": ("logits",),
    "image": ("value",),
    "table": ("value",),
    "ranking": ("value",),
    "cluster": ("value",),
    "effect": ("value",),
    "position": ("value",),
    "segments": ("logits",),
    "audio": ("value",),
    "array": ("value",),
}
FORMS = tuple(FORM_KINDS)

# 結論と意思決定を使える列の出力の形
COLUMN_FORMS = ("class", "value", "distribution", "position")

# 出力の形ごとに要るデータセットのタスク (無い形はタスクを問わない形)
FORM_TASKS = {
    "class": ("classification",),
    "value": ("regression", "forecasting"),
    "distribution": ("regression", "forecasting"),
    "position": ("regression",),
}

# 正解の出どころの種類 (ML-EDA のバージョン 2 の target.origin と同じ)
ORIGIN_TYPES = ("process", "annotation", "measurement", "synthetic",
                "unknown")

# 入力の中身の出どころ (state と time は繰り返しの手順の中身と時刻)
INPUT_SOURCES = ("features", "items", "state", "time", COLUMN, TAKES, TABLES)

# 式の推論パッケージだけに書ける出どころと, そのバージョン (表の列の座標と, 途
# 中の名前に渡す測ったデータと, 1 件が表の何行かになる値)
SOURCE_VERSIONS = {COLUMN: (FORMULA_BUNDLE_VERSION, NEAR_BUNDLE_VERSION),
                   TAKES: (TAKES_BUNDLE_VERSION,),
                   TABLES: (TABLES_BUNDLE_VERSION,)}

# 推論パッケージを作るときに確かめる見本の件数 (雑音だけの推論パッケージは作る件数).
# 式の推論パッケージは見本を一度に計算するので, 1 件の計算が大きくてもメモリが足
# りるように, 件どうしで計算する式かを確かめる件数と同じにする
SAMPLE_ROWS = CHECKED_ITEMS
NOISE_SAMPLE_ROWS = 2

# 雑音だけの推論パッケージの入力の出どころ
NOISE_SOURCES = ("state", "time")

# 読める ML-Found の run.json のバージョン
RUN_FORMAT_VERSION = 1

# 実験の記録と比べるときに推論する行の上限, 比べられないときの行の数,
# 1 回に推論する行の数, 合うとみなす差 (割合)
CHECK_ROWS = 50000
CHECK_SAMPLE_ROWS = 256
CHECK_BATCH = 256
CHECK_TOLERANCE = 0.02

# 実験の監視した指標の名前 (/ の後) から, 比べられる指標. miou は
# 画像の領域のテンプレートが iou と同じ値 (背景を除くクラスの IoU の平均) で記録
# する名前
METRIC_NAMES = {
    "acc": "acc", "accuracy": "acc", "mae": "mae", "iou": "iou",
    "miou": "iou", "chamfer": "chamfer",
}

# バージョン 2 のデータセットの推論パッケージの, 出力の形ごとの確認の指標
ITEM_METRICS = {"mask": "iou", "point_cloud": "chamfer"}

# ランキングの出力の形を make_bundle に渡したときのエラー
RANKING_ONLY = (
    "ランキングの出力の形 (ranking) の推論パッケージは make_rank_bundle で作ってください。"
)

# 群分けの出力の形を make_bundle に渡したときのエラー
GROUP_ONLY = (
    "グループ分けの出力の形 (cluster) の推論パッケージは make_group_bundle で作ってください。"
)

# 効果の出力の形を make_bundle に渡したときのエラー
EFFECT_ONLY = (
    "効果の出力の形 (effect) の推論パッケージは make_uplift_bundle か "
    "make_price_bundle で作ってください。"
)

# 時間の区間の出力の形を, データセットの無い推論パッケージかファイルの組の
# データセットに渡したときのエラー
SEGMENTS_ONLY = (
    "時間の区間の出力の形 (segments) は、データの分析の段階で 1 件ごとの配列に"
    "書き出したデータセット (ファイルの組ではないもの) から作る推論パッケージ"
    "だけに使えます。"
)

# 音声の出力の形を, 音声を 1 件ごとの配列にしたデータセットの無い推論
# パッケージかファイルの組のデータセットに渡したときのエラー
AUDIO_ONLY = (
    "音声の出力の形 (audio) は、データの分析の段階で音声を 1 件ごとの配列に"
    "書き出したデータセット (ファイルの組ではないもの) から作る推論パッケージ"
    "だけに使えます。"
)

# 数値の配列の出力の形を, データセットの無い推論パッケージかファイルの組の
# データセットに渡したときのエラー
ARRAY_ONLY = (
    "数値の配列の出力の形 (array) は、データの分析の段階で数値の配列を 1 件"
    "ごとに書き出したデータセット (ファイルの組ではないもの) から作る推論"
    "パッケージだけに使えます。"
)


@dataclass
class Bundle:
    # 推論パッケージのディレクトリ
    path: Path
    # inference.yaml の中身
    info: dict
    # 前処理 (ML-EDA のデータセットの説明とレシピ. 分割の表は持たない)
    dataset: Dataset
    # モデルの定義
    spec: dict
    # 組み立てて重みを読んだモデル (使うときに作る)
    cache: dict = field(default_factory=dict)

    @property
    def task(self) -> str:
        """
        タスクの種類を返す関数

        Parameters
        ----------
        None

        Returns
        ----------
        task: str
            classification, regression, forecasting など
        """
        # データセットの説明の task (学習済みのモデルの推論パッケージは出力の形から.
        # 式の答えは, データセットの正解と同じものとは限らないので空)
        if self.from_formula:
            return ""
        if self.from_ready:
            task = "classification" if self.form == "class" else ""
            return task
        task = str(self.dataset.info.get("task", ""))

        return task

    @property
    def classes(self) -> list[str]:
        """
        分類のクラスの名前を番号の順で返す関数

        Parameters
        ----------
        None

        Returns
        ----------
        classes: list[str]
            クラスの名前 (分類でなければ空)
        """
        # データセットの説明の classes (学習済みのモデルの推論パッケージは出力の形の
        # classes. 重みの説明の種類の名前の表. 時間の区間も出力の形の classes)
        if self.from_ready or self.form == "segments":
            classes = [
                str(c) for c in self.output_info.get("classes") or []
            ]
            return classes
        if self.from_formula:
            return []
        classes = [str(c) for c in self.dataset.info.get("classes") or []]

        return classes

    @property
    def kind(self) -> str:
        """
        データの種類を返す関数

        Parameters
        ----------
        None

        Returns
        ----------
        kind: str
            table, timeseries, image, text, pointcloud, audio, array, items
            (バージョン 2 のデータセットの推論パッケージ), noise (雑音だけの推論パッケージ),
            points (座標の式の推論パッケージ), takes (測ったデータを渡す式の推論
            パッケージ), graph (頂点の表と辺の表を渡す式の推論パッケージ),
            ready (学習済みのモデルの推論パッケージ), rank (ランキングの推論パッケー
            ジ), group (群分けの推論パッケージ), anomaly (異常の度合いの推論パッ
            ケージ), uplift (効果の推論パッケージ), price (値段の推論パッケージ),
            demand (需要の推論パッケージ), search (検索の推論パッケージ)
        """
        # 効果の推論パッケージ (バージョン 12 と 18) の uplift, 値段の推論パッケージ (バージョン 13) の price,
        # 需要の推論パッケージ (バージョン 14) の demand
        if self.from_uplift:
            kind = "uplift"
            return kind
        if self.from_price:
            kind = "price"
            return kind
        if self.from_demand:
            kind = "demand"
            return kind
        if self.from_search:
            kind = "search"
            return kind

        # バージョン 2 のデータセットの推論パッケージはファイルの組, 雑音だけの推論パッケージは雑音
        if self.from_anomaly:
            kind = "anomaly"
            return kind
        if self.from_items:
            kind = "items"
            return kind
        if self.from_group:
            kind = "group"
            return kind
        if self.from_ready:
            kind = "ready"
            return kind
        if self.from_rank:
            kind = "rank"
            return kind
        if self.from_points:
            kind = "points"
            return kind
        if self.from_takes:
            kind = "takes"
            return kind
        if self.from_noise:
            kind = "noise"
            return kind
        kind = str(self.dataset.info.get("kind", "table"))
        if kind not in TABLE_KINDS and self.from_beside and takes_rows(
            self.info["inputs"], self.dataset.info
        ):
            # 写真などと一緒に置いた表の数と文だけを使う式には, 表だけを渡す
            kind = "table"

        return kind

    @property
    def from_formula(self) -> bool:
        """
        式でつないだモデルの推論パッケージかを返す関数

        Parameters
        ----------
        None

        Returns
        ----------
        formula: bool
            モデルの定義が式 (バージョン 26, 27, 29) なら True
        """
        formula = is_formula(self.spec)

        return formula

    @property
    def from_points(self) -> bool:
        """
        座標だけから値を求める式の推論パッケージかを返す関数

        Parameters
        ----------
        None

        Returns
        ----------
        points: bool
            モデルの定義が, 座標だけを受け取る式なら True
        """
        points = self.from_formula and is_points(self.spec)

        return points

    @property
    def from_tables(self) -> bool:
        """
        1 件が表の何行かになる値を渡す式の推論パッケージかを返す関数

        Parameters
        ----------
        None

        Returns
        ----------
        tables: bool
            グラフの頂点の表と辺の表などを渡す式なら True
        """
        tables = self.from_formula and is_tabled(self.spec)

        return tables

    @property
    def from_takes(self) -> bool:
        """
        途中の名前に測ったデータを渡す式の推論パッケージかを返す関数

        Parameters
        ----------
        None

        Returns
        ----------
        takes: bool
            モデルの定義が, 測ったデータの配列か表だけを受け取る式なら True
        """
        takes = self.from_formula and is_takes(self.spec)

        return takes

    @property
    def from_columns(self) -> bool:
        """
        表の列から値を求める式の推論パッケージかを返す関数

        Parameters
        ----------
        None

        Returns
        ----------
        columns: bool
            モデルの定義が式で, 学習に使ったデータセットが表か, 写真などと一緒に
            置いた表の列か, 前後の行の写真などを受け取るなら True (何も受け取ら
            ない式は False)
        """
        columns = self.from_formula and not self.from_draws and (
            is_columns(self.dataset.info) or self.from_beside and any(
                item["source"] == COLUMN
                for item in self.info["inputs"].values()
            ) or self.from_near
        )

        return columns

    @property
    def from_near(self) -> bool:
        """
        前後の行の写真などの値を渡す式の推論パッケージかを返す関数

        Parameters
        ----------
        None

        Returns
        ----------
        near: bool
            前後の行の値を並べる入力があれば True. どの行が続いているかを, 表の
            列から決める
        """
        near = self.from_formula and bool(
            near_inputs(self.info.get("inputs") or {})
        )

        return near

    @property
    def from_beside(self) -> bool:
        """
        写真などに組にしたものや表の列を足したデータか, 表に文の列を足したデー
        タの, 式の推論パッケージかを返す関数

        Parameters
        ----------
        None

        Returns
        ----------
        beside: bool
            モデルの定義が, データを受け取る式で, 学習に使ったデータセットがファイ
            ルの中身に入力データを足したものか, 表に文の列を足したものなら True
        """
        beside = self.from_formula and not self.from_draws and (
            is_beside(self.dataset.info)
        )

        return beside

    @property
    def from_draws(self) -> bool:
        """
        乱数だけから新しい値を作る式の推論パッケージかを返す関数

        Parameters
        ----------
        None

        Returns
        ----------
        draws: bool
            モデルの定義が, データも座標も受け取らない式なら True
        """
        draws = self.from_formula and is_draws(self.spec)

        return draws

    @property
    def from_items(self) -> bool:
        """
        バージョン 2 のデータセットの推論パッケージかを返す関数

        Parameters
        ----------
        None

        Returns
        ----------
        items: bool
            items (1 件の扱い) を持つ推論パッケージなら True
        """
        # バージョン 4 の items の有無
        items = self.info.get("items") is not None

        return items

    @property
    def from_noise(self) -> bool:
        """
        データを受け取らない雑音だけの推論パッケージかを返す関数

        Parameters
        ----------
        None

        Returns
        ----------
        noise: bool
            dataset が null の推論パッケージ (バージョン 5) か, 乱数だけから
            作る式の推論パッケージなら True
        """
        # 式は, 答えの形を決めるためのデータセットを持っていても, 渡すのは件数と種
        if self.from_draws:
            return True

        # dataset が null で, 学習済みのモデルの推論パッケージでもランキングの推論パッケージでも群分け
        # の推論パッケージでも異常の度合いの推論パッケージでも効果の推論パッケージでも値段の推論パッケージでも需要の
        # 推論パッケージでも座標の式や測ったデータを渡す式の推論パッケージでも言語
        # モデルの推論パッケージでもない推論パッケージ
        # (バージョン 5 と, 表の出力のバージョン 7)
        noise = self.info.get("dataset") is None and not (
            self.from_ready or self.from_rank or self.from_group
            or self.from_anomaly or self.from_uplift or self.from_price
            or self.from_demand or self.from_search or self.from_points
            or self.from_takes or self.from_language
        )

        return noise

    @property
    def from_language(self) -> bool:
        """
        渡した文の続きを書く, 言語モデルの推論パッケージかを返す関数

        Parameters
        ----------
        None

        Returns
        ----------
        language: bool
            language (文の渡し方と書かせ方) を持つ推論パッケージ (バージョン
            28 と 30) なら True
        """
        language = self.info.get("language") is not None

        return language

    @property
    def from_ready(self) -> bool:
        """
        学習しない学習済みのモデルの推論パッケージかを返す関数

        Parameters
        ----------
        None

        Returns
        ----------
        ready: bool
            ready (学習済みのモデルの出どころと前処理) を持つ推論パッケージ (バージョン 6) なら
            True
        """
        # バージョン 6 の ready の有無
        ready = self.info.get("ready") is not None

        return ready

    @property
    def from_rank(self) -> bool:
        """
        ユーザーごとに品物を並べる推論パッケージかを返す関数

        Parameters
        ----------
        None

        Returns
        ----------
        rank: bool
            rank (番号の表と品物の埋め込みの索引) を持つ推論パッケージ (バージョン 8) なら
            True
        """
        # バージョン 8 の rank の有無
        rank = self.info.get("rank") is not None

        return rank

    @property
    def from_group(self) -> bool:
        """
        行を群に割り当てる推論パッケージかを返す関数

        Parameters
        ----------
        None

        Returns
        ----------
        group: bool
            group (列の符号化と群の中心) を持つ推論パッケージ (バージョン 9, 10, 16, 17) なら
            True
        """
        # バージョン 9, 10, 16, 17 の group の有無
        group = self.info.get("group") is not None

        return group

    @property
    def from_anomaly(self) -> bool:
        """
        行ごとの異常の度合いを出す推論パッケージかを返す関数

        Parameters
        ----------
        None

        Returns
        ----------
        anomaly: bool
            anomaly (度合いの決め方と前処理のレシピ) を持つ推論パッケージ (バージョン 11)
            なら True
        """
        # バージョン 11 の anomaly の有無
        anomaly = self.info.get("anomaly") is not None

        return anomaly

    @property
    def from_uplift(self) -> bool:
        """
        行ごとの効果を見積もる推論パッケージかを返す関数

        Parameters
        ----------
        None

        Returns
        ----------
        uplift: bool
            uplift (効果の決め方と前処理のレシピ) を持つ推論パッケージ (バージョン 12 と 18)
            なら True
        """
        # バージョン 12 と 18 の uplift の有無
        uplift = self.info.get("uplift") is not None

        return uplift

    @property
    def from_price(self) -> bool:
        """
        行ごとに値段を選ぶ推論パッケージかを返す関数

        Parameters
        ----------
        None

        Returns
        ----------
        price: bool
            price (値段の決め方と前処理のレシピ) を持つ推論パッケージ (バージョン 13) なら
            True
        """
        # バージョン 13 の price の有無
        price = self.info.get("price") is not None

        return price

    @property
    def from_demand(self) -> bool:
        """
        先の需要の分位点から発注の数を決める推論パッケージかを返す関数

        Parameters
        ----------
        None

        Returns
        ----------
        demand: bool
            demand (需要の決め方と前処理のレシピ) を持つ推論パッケージ (バージョン 14) なら
            True
        """
        # バージョン 14 の demand の有無
        demand = self.info.get("demand") is not None

        return demand

    @property
    def from_search(self) -> bool:
        """
        問いの写真に近い索引の写真を返す推論パッケージかを返す関数

        Parameters
        ----------
        None

        Returns
        ----------
        search: bool
            search (索引の写真の並びと埋め込み) を持つ推論パッケージ (バージョン 15) なら
            True
        """
        # バージョン 15 の search の有無
        search = self.info.get("search") is not None

        return search

    @property
    def mask_values(self) -> Optional[list[int]]:
        """
        領域のクラスの番号ごとの領域の値を返す関数

        Parameters
        ----------
        None

        Returns
        ----------
        values: Optional[list[int]]
            番号ごとの値 (バージョン 2 のデータセットの領域の推論パッケージでなければ None)
        """
        # items の values
        values = (self.info.get("items") or {}).get("values")

        return values

    @property
    def role(self) -> str:
        """
        役割を返す関数

        Parameters
        ----------
        None

        Returns
        ----------
        role: str
            predict, generate, rank, group, effect (バージョン 2 までは predict)
        """
        # バージョン 2 までの推論パッケージは列の予測
        role = str(self.info.get("role") or "predict")

        return role

    @property
    def output_info(self) -> dict:
        """
        出力の形の説明を返す関数

        Parameters
        ----------
        None

        Returns
        ----------
        output: dict
            form と形ごとの欄 (バージョン 2 までは form をタスクから)
        """
        # バージョン 2 までは分類がクラス, 他は値
        output = dict(self.info.get("output") or {})
        if not output.get("form"):
            output["form"] = form_of_task(self.task)

        return output

    @property
    def embedding_width(self) -> Optional[int]:
        """
        学習済みのモデルの埋め込みの幅を返す関数

        Parameters
        ----------
        None

        Returns
        ----------
        width: Optional[int]
            埋め込みの推論パッケージは output.shape の幅, 学習済みの埋め込みの群分けの
            推論パッケージは group.width, 検索の推論パッケージは search.width (他は None)
        """
        # 1 件の形は (幅,). 群分けは群の中心の幅, 検索は索引の幅
        if self.from_group:
            width = int(self.info["group"]["width"])
            return width
        if self.from_search:
            width = int(self.info["search"]["width"])
            return width
        shape = self.output_info.get("shape")
        width = int(shape[0]) if self.form == "vector" and isinstance(
            shape, list
        ) and shape else None

        return width

    @property
    def form(self) -> str:
        """
        出力の形を返す関数

        Parameters
        ----------
        None

        Returns
        ----------
        form: str
            class, value, distribution, mask, point_cloud, vector, text,
            image, table, ranking, cluster, effect, position, segments,
            audio, array のどれか
        """
        # 出力の形の説明の form
        form = str(self.output_info["form"])

        return form

    @property
    def column_output(self) -> bool:
        """
        結論と意思決定を使える列の出力かを返す関数

        Parameters
        ----------
        None

        Returns
        ----------
        column: bool
            class, value, distribution, position なら True (異常の度合いの
            推論パッケージと需要の推論パッケージは False)
        """
        # 1 行に 1 つのクラスか値 (確率でも目的の列の値でもない異常の度合い
        # と, 発注を決める日の行だけを返す需要の分位点は除外)
        column = self.form in COLUMN_FORMS and not (
            self.from_anomaly or self.from_demand
        )

        return column

    @property
    def audio_rate(self) -> Optional[int]:
        """
        出力の音声のサンプリング周波数を返す関数

        Parameters
        ----------
        None

        Returns
        ----------
        rate: Optional[int]
            式で求めた音は, 出力の欄に書いた rate. ほかは, レシピの 1 件ごとの
            前処理の最後の resample の rate (無ければ None)
        """
        sound = kept_sound(self)
        if sound is not None:
            return sound["rate"]

        # 入力の音声をそろえた周波数 (出力の波形も同じ周波数)
        steps = (self.dataset.recipe or {}).get("item_steps") or []
        rates = [
            step.get("rate") for step in steps
            if isinstance(step, dict) and step.get("op") == "resample"
        ]
        rate = int(rates[-1]) if rates and rates[-1] is not None else None

        return rate

    @property
    def procedure(self) -> Optional[dict]:
        """
        繰り返しの手順の設定を返す関数

        Parameters
        ----------
        None

        Returns
        ----------
        procedure: Optional[dict]
            name, steps, seed, options (無ければ None)
        """
        # 書かれていなければ 1 回の推論
        procedure = self.info.get("procedure") or None

        return procedure

    @property
    def output_kind(self) -> str:
        """
        モデルの出力の扱い方を返す関数

        Parameters
        ----------
        None

        Returns
        ----------
        kind: str
            logits, probabilities, value のどれか
        """
        # 書かれていなければ, 出力の形の既定 (分類は logits, 値は value.
        # モデルを持たない推論パッケージも)
        kind = (self.info.get("model") or {}).get("kind") or FORM_KINDS[
            self.form
        ][0]

        return kind

    @property
    def weights_path(self) -> Path:
        """
        重みのファイルの場所を返す関数

        Parameters
        ----------
        None

        Returns
        ----------
        path: Path
            重みのファイル (推論パッケージからの相対パスは推論パッケージの中に解決)
        """
        # 絶対パスはそのまま, 相対パスは推論パッケージから
        path = Path(self.info["model"]["weights"]).expanduser()
        if not path.is_absolute():
            path = inside(self.path, str(self.info["model"]["weights"]))

        return path

    def input_plan(self) -> dict:
        """
        モデルの入力ごとの中身の出どころを返す関数

        Parameters
        ----------
        None

        Returns
        ----------
        plan: dict
            入力の名前ごとの source と prepend (定義の inputs の順. 1 件の
            配列の行を選ぶ入力は row も, 番号にした tokenizer を書いた入力は
            tokenizer も)
        """
        # 書かれていない入力は, データの種類から選ぶ (雑音だけの推論パッケージは
        # 手順の中身)
        written = self.info.get("inputs") or {}
        default = (
            COLUMN if self.from_points or self.from_columns else
            "features" if self.kind in ("table", "timeseries") else
            "state" if self.from_noise else "items"
        )
        plan = {}
        for name in self.spec["inputs"]:
            item = written.get(name) or {}
            plan[name] = {
                "source": item.get("source", default),
                "prepend": [int(v) for v in item.get("prepend") or []],
            }
            # 1 件の配列の行を選ぶ入力 (学習済みのモデルの tokenizer の文の
            # input_ids と attention_mask) と, 番号にした tokenizer
            if item.get("row") is not None:
                plan[name]["row"] = int(item["row"])
            if item.get("tokenizer") is not None:
                plan[name]["tokenizer"] = dict(item["tokenizer"])
            # 足した入力データの中身を受ける入力 (書いていなければ先頭の入力データ)
            if item.get("material") is not None:
                plan[name]["material"] = str(item["material"])
            # 前後の行の値を並べる入力の, 並べる行がどの件かの列
            if item.get(ROWS) is not None:
                plan[name][ROWS] = [*map(str, item[ROWS])]

        return plan

    @property
    def added_materials(self) -> dict[str, dict]:
        """
        足した入力データのうち, 中身を列の値から読むものを返す関数 (表の列は
        学習に使う列 features に入るので除く)

        Parameters
        ----------
        None

        Returns
        ----------
        materials: dict[str, dict]
            入力データの名前から, データセットの説明の入力データ (kind と column). 式の推論
            パッケージでは, 式が使うものだけ
        """
        used = {item["name"] for item in needed_materials(self)} if (
            self.from_beside
        ) else None
        materials = {
            item["name"]: item
            for item in (self.dataset.info.get("materials") or [])[1:]
            if item["kind"] != "table" and (
                used is None or item["name"] in used
            )
        }

        return materials

    @property
    def state_start(self) -> Optional[str]:
        """
        番号の並びから始まる手順で, source が state の入力を何から始めるかを
        返す関数

        データセットの種類ではなく入力の出どころで決める. state の入力の
        ほかにデータの入力 (features, items) があれば, モデルはデータを
        条件として受け, 文を出す側の入力を別に持つ (encoder-decoder の
        decoder_input_ids など). このときは始まりの番号 (prepend) だけから
        生成する. 無ければ state の入力がデータの入力そのもので, 渡した
        番号の並びの続きを書く (文の続きを書くモデル). データの入力を
        受けながら続きを書くモデル (attention_mask を items で受ける
        CausalLM など) は, この見分け方では表せない

        Parameters
        ----------
        None

        Returns
        ----------
        start: Optional[str]
            prepend (始まりの番号から), items (渡した番号の並びの続き).
            番号の並びから始まる手順でなければ None
        """
        # 手順が無いか, 雑音から始まる手順なら決めない
        procedure = self.procedure
        if not procedure or get_procedure(
            str(procedure["name"])
        ).start != "given":
            return None
        others = [
            item for item in self.input_plan().values()
            if item["source"] not in NOISE_SOURCES
        ]
        start = "prepend" if others else "items"

        return start

    def require_column(self, what: str) -> None:
        """
        列の出力 (クラスか値) の推論パッケージでなければエラーにする関数

        Parameters
        ----------
        what: str
            使おうとした機能の名前

        Returns
        ----------
        None

        Raises
        ----------
        ValueError
            列の出力でない推論パッケージの場合
        """
        # 結論と意思決定は 1 行に 1 つのクラスか値が前提. 学習済みのモデルの
        # 推論パッケージは測るデータ無し. 異常の度合いは確率でなく, 効果は 2 つの予測
        # の差, 値段の推論パッケージは候補の値段ごとの予測, 需要の推論パッケージは商品ごとの
        # 発注を決める日の分位点, 検索の推論パッケージは問いごとの上位 K 件なのでエラー
        if self.from_search:
            raise ValueError(
                f"検索の推論パッケージには {what} を使えません (使えるのは検索の判断 "
                "{type: search, k} だけ)。"
            )
        if self.from_demand:
            raise ValueError(
                f"需要の推論パッケージには {what} を使えません (使えるのは発注の判断 "
                "{type: order, shortage_cost, holding_cost, max_order} だけ)。"
            )
        if self.from_price:
            raise ValueError(
                f"値段の推論パッケージには {what} を使えません (使えるのは値段の判断 "
                "{type: price, candidates, max_change} だけ)。"
            )
        if self.from_uplift:
            raise ValueError(
                f"効果の推論パッケージには {what} を使えません (使えるのは効果の上位"
                "から配る判断 {type: treat, budget} だけ)。"
            )
        if self.from_anomaly:
            raise ValueError(
                f"異常スコアの推論パッケージには {what} を使えません (使えるのは異常スコア"
                "の上位から回す振り分け {type: triage, capacity} だけ)。"
            )
        if self.from_ready:
            raise ValueError(
                f"学習済みのモデルの推論パッケージはデータセットと予測誤差の記録が無い"
                f"ので、{what} を使えません。"
            )
        if not self.column_output:
            raise ValueError(
                f"出力の形が {self.form} の推論パッケージには {what} を使えません "
                f"(使えるのは {'、'.join(COLUMN_FORMS)} の推論パッケージだけ)。"
            )
        if len(self.targets) > 1:
            raise ValueError(
                f"正解の列が複数の推論パッケージには、{what}を使えません。"
                "予測の表の prediction:<列> の値を見てください。"
            )

    @property
    def targets(self) -> list[str]:
        """
        データセットの正解の列の名前の並びを返す関数

        Parameters
        ----------
        None

        Returns
        ----------
        targets: list[str]
            説明の targets (正解の列が 1 つなら, 目的の列 1 つか空. 式の推論
            パッケージは, 正解の列を予測しないので空)
        """
        if self.from_formula:
            return []

        # 複数の正解の列は ML-EDA の説明の targets
        info = self.dataset.info if self.dataset is not None else {}
        target = info.get("target")
        targets = list(info.get("targets") or ([target] if target else []))

        return targets

    def model(self) -> Any:
        """
        定義からモデルを組み立て, 重みを読み込んで返す関数

        Parameters
        ----------
        None

        Returns
        ----------
        model: nn.Module
            推論のモードのモデル (cpu)
        """
        # 2 回目からは作ったものを使う
        if "model" in self.cache:
            return self.cache["model"]

        # 定義から組み立て, 重みだけを読み込む (pickle の任意のコードは不可).
        # 外部の重みは学習した重みに含まれるので読まない. 出どころから読む
        # ノードがあれば, 読めないときにノードと出どころを添えたエラー
        sourced = [
            record for record in self.info["model"].get("pretrained") or []
            if record.get("place") == "source"
        ]

        # 全ての重みと公開のモデルの設定を写してあれば, 配布元を読まない
        whole = not sourced and has_hub_settings(self.path)
        try:
            model = build_model(
                self.spec, seed=0, load_weights=False, base_dir=self.path,
                pretrained=not whole
            )
        except Exception as error:
            if not sourced:
                raise
            names = "、".join(
                f"{r['node']} ({r.get('hub_id') or r.get('model') or ''} "
                f"リビジョン {r.get('pinned_revision')})" for r in sourced
            )
            raise ValueError(
                f"出どころから読むノード {names} を含むモデルを組み立てられ"
                f"ません ({type(error).__name__}: {inner(error)})。ネットワーク、"
                "トークン (HF_TOKEN)、出どころのリビジョンが残っているかを確認して"
                "ください。"
            ) from error
        state = torch.load(
            self.weights_path, map_location="cpu", weights_only=True
        )
        if self.from_formula:
            # 重みを写さない推論パッケージは, ほかの式と同じファイルを読む
            built = model.state_dict()
            state = {key: value for key, value in state.items()
                     if key in built}
        if self.from_language:
            from ml_inference.language import finish_model, fit_vocabulary

            fit_vocabulary(model, state)
        if sourced:
            self.cache["pretrained_warnings"] = list(
                self.cache.get("source_warnings") or []
            ) + load_sourced(
                model, state, sourced, self.spec, self.from_ready
            )
        else:
            # 半分の精度で配られたモデルは, 組み立てた直後の型が学習のときと違う
            # ことがある. 値が丸められないように, 型ごと置き換える
            model.load_state_dict(state, assign=whole)
        if self.from_language:
            finish_model(self, model)
        model.eval()
        if self.from_ready and self.form != "class":
            # 学習済みのモデルの埋め込みは分類の最後の層の入力
            model = ReadyEmbedding(model, self.embedding_width).eval()
        self.cache["model"] = model

        return model


def load_sourced(
    model: Any, state: dict, sourced: list, spec: dict, pinned: bool = False
) -> list[str]:
    """
    出どころから読むノードの重みを hash で確かめる関数

    出どころから読むノードを除いた推論パッケージの重みを読み込み, 出どころの重みを
    記録の hash と比べる

    Parameters
    ----------
    model: nn.Module
        定義から組み立てたモデル (出どころの重みを読んだもの)
    state: dict
        推論パッケージの重み (出どころから読むノードを除いたもの)
    sourced: list
        出どころから読むノードの記録
    spec: dict
        推論パッケージのモデルの定義
    pinned: bool = False
        hash の違いをエラーにするか (学習済みのモデルの推論パッケージは重みを hash で
        固定する)

    Returns
    ----------
    messages: list[str]
        hash の違ったノードの警告の文 (無ければ空)

    Raises
    ----------
    ValueError
        足りない重みが出どころから読むノードのものだけでない場合と, hash の
        違ったノードが外部の重み (weights) を重ねる場合 (外部の重みを
        読まずに組み立てるので, 出どころの重みと違う) と, 学習済みのモデルの
        推論パッケージで hash が違う場合
    """
    # 足りないキーは出どころから読むノードのものだけ
    built = model.state_dict()
    expected = set()
    for record in sourced:
        expected.update(node_keys(built, str(record["node"])))
    missing = set(built) - set(state)
    extra = set(state) - set(built)
    if missing != expected or extra:
        raise ValueError(
            "推論パッケージの重みが定義と合いません (足りない重み "
            f"{len(missing - expected)} 個、余る重み {len(extra)} 個)。"
        )
    model.load_state_dict(state, strict=False)

    # 出どころの重みと推論パッケージを作ったときの重みの比べ (違えば警告. 推論は続行.
    # 外部の重みを重ねたノードは, 重ねた重みが推論パッケージに無いのでエラー)
    messages = []
    for record in sourced:
        node = str(record["node"])
        found = state_hash(built, node_keys(built, node))
        if found != record.get("sha256") and layers_weights(spec, node):
            raise ValueError(
                f"ノード {node} は出どころから読む記録ですが、定義で外部の"
                "重み (weights) を重ねています。推論パッケージは外部の重みを読まずに"
                "組み立てるので、推論パッケージを作ったときの重みになりません。今の"
                "ライブラリで推論パッケージを作り直してください (重ねたノードの重みは"
                "推論パッケージに含めます)。"
            )
        if found != record.get("sha256") and pinned:
            raise ValueError(
                f"学習済みのモデルの推論パッケージのノード {node} の出どころから読んだ重み "
                f"({record.get('model') or ''} リビジョン "
                f"{record.get('pinned_revision')}) の hash が推論パッケージと違います "
                f"(推論パッケージ {str(record.get('sha256'))[:12]}…、読んだもの "
                f"{found[:12]}…)。置いた重みのファイルが違うか、出どころの"
                "重みが入れ替わりました。"
            )
        if found != record.get("sha256"):
            message = (
                f"ノード {node} の出どころから読んだ重み "
                f"({record.get('hub_id') or record.get('model') or ''} "
                f"リビジョン {record.get('pinned_revision')}) が、推論パッケージを作ったとき"
                "と違います。出どころの重みが入れ替わったか、リビジョンを固定できない"
                "部品です。予測が推論パッケージを作ったときと変わることがあります。"
            )
            warnings.warn(message)
            messages.append(message)

    return messages


def form_of_task(task: str) -> str:
    """
    バージョン 2 までの推論パッケージの出力の形を, タスクから決める関数

    Parameters
    ----------
    task: str
        データセットのタスク

    Returns
    ----------
    form: str
        分類は class, 他は value
    """
    # バージョン 2 までは列の予測だけ
    form = "class" if task == "classification" else "value"

    return form


def inside(root: Path, relative: str) -> Path:
    """
    推論パッケージからの相対パスを, 推論パッケージの外に出ないことを確かめて解決する関数

    Parameters
    ----------
    root: Path
        推論パッケージのディレクトリ
    relative: str
        推論パッケージからの相対パス

    Returns
    ----------
    path: Path
        解決したパス

    Raises
    ----------
    ValueError
        絶対パスか, 推論パッケージの外を指す場合
    """
    # .. や絶対パスで外に出るものはエラー
    base = root.resolve()
    path = (base / relative).resolve()
    if Path(relative).is_absolute() or (
        path != base and base not in path.parents
    ):
        raise ValueError(f"{relative} は推論パッケージの外を指しています。")

    return path


def check_info(info: Any) -> list[str]:
    """
    inference.yaml の中身の形を確かめる関数

    Parameters
    ----------
    info: Any
        読み込んだ inference.yaml

    Returns
    ----------
    errors: list[str]
        エラーの一覧 (無ければ空)
    """
    # 一番上の形と必須の項目
    if not isinstance(info, dict):
        return ["inference.yaml の中身が辞書ではありません。"]
    errors = []
    unknown = [k for k in info if k not in TOP_KEYS]
    if unknown:
        errors.append(f"知らない項目があります: {'、'.join(map(str, unknown))}。")
    version = info.get("format_version")
    if not isinstance(version, int) or isinstance(version, bool):
        errors.append("format_version が整数ではありません。")
    model = info.get("model")
    # (距離に基づく度合いの推論パッケージはモデル無しの空の欄)
    distance = version == ANOMALY_BUNDLE_VERSION and isinstance(
        info.get("anomaly"), dict
    ) and info["anomaly"].get("score") == "distance"
    if model is None and distance:
        model = {}
    elif not isinstance(model, dict) or not model.get("spec") or (
        not model.get("weights")
    ):
        errors.append("model に spec と weights が必要です。")
    elif model.get("kind") not in (None, *OUTPUT_KINDS):
        errors.append(
            f"model.kind は {'、'.join(OUTPUT_KINDS)} のどれかにしてください。"
        )
    elif model.get("pretrained") is not None:
        errors.extend(check_pretrained(model["pretrained"]))
    if isinstance(model, dict) and model.get("target_scale") is not None:
        errors.extend(check_target_scale(model["target_scale"]))
    if info.get("dataset") is None and version not in DATASETLESS_VERSIONS:
        errors.append("dataset (データセットの説明の場所) が必要です。")
    elif info.get("dataset") is not None and not info.get("dataset"):
        errors.append("dataset (データセットの説明の場所) が空です。")

    # 入力ごとの出どころ
    inputs = info.get("inputs") or {}
    if not isinstance(inputs, dict):
        errors.append("inputs は入力の名前ごとの辞書にしてください。")
        inputs = {}
    for name, item in inputs.items():
        if not isinstance(item, dict):
            errors.append(f"inputs.{name} が辞書ではありません。")
            continue
        if item.get("source", "features") not in INPUT_SOURCES:
            errors.append(
                f"inputs.{name}.source は {'、'.join(INPUT_SOURCES)} の"
                "どちらかにしてください。"
            )
        elif version not in SOURCE_VERSIONS.get(
            item.get("source"), (version,)
        ):
            known = " か ".join(map(str, SOURCE_VERSIONS[item["source"]]))
            errors.append(
                f"inputs.{name}.source の {item['source']} は、式の推論パッケージ "
                f"(バージョン {known}) だけに書けます。"
            )
        prepend = item.get("prepend") or []
        if not isinstance(prepend, list) or not all(
            isinstance(v, int) and not isinstance(v, bool) for v in prepend
        ):
            errors.append(f"inputs.{name}.prepend は整数の並びにしてください。")
        errors.extend(check_row(name, item))
        errors.extend(check_near(name, item, version == NEAR_BUNDLE_VERSION))
    errors.extend(check_tables(info, version == TABLES_BUNDLE_VERSION))

    # 複素数の出力はバージョン 25 と, 式の推論パッケージだけ
    output = info.get("output")
    if version in FORMULA_VERSIONS:
        errors.extend(check_formula_info(info))
    elif isinstance(output, dict) and output.get("dtype") is not None and (
        version != COMPLEX_BUNDLE_VERSION
    ):
        errors.append(
            "複素数の出力 (output.dtype) を持つ推論パッケージはバージョン "
            f"{COMPLEX_BUNDLE_VERSION} にしてください。"
        )

    # 足した入力データを受ける入力はバージョン 24 から 26 だけ (知らない読む側が,
    # 先頭の入力データを渡して読み違えないように). 24 から 26 の残りの決まりは, 入力データが
    # 1 つのときの番号で確かめる
    added = any(isinstance(item, dict) and item.get("material") is not None
                for item in inputs.values())
    if added and version not in MIXED_VERSIONS:
        errors.append(
            "足した入力データ (material) を受ける入力がある推論パッケージはバージョン "
            f"{MATERIAL_BUNDLE_VERSION} にしてください。"
        )
    if version in MIXED_VERSIONS:
        version = form_version(
            output if isinstance(output, dict) else {}, inputs
        )

    # 行を選ぶ入力とバージョン 19 は必ずセットにする (バージョン 20, 21, 22
    # も行を選ぶ入力を持てる)
    rows = any(
        isinstance(item, dict) and item.get("row") is not None
        for item in inputs.values()
    )
    if rows and version not in ROW_VERSIONS:
        errors.append(
            "1 件の配列の行 (row) を選ぶ入力がある推論パッケージはバージョン "
            f"{'、'.join(map(str, ROW_VERSIONS))} のどれかにしてください。"
        )
    elif not rows and version == ROW_BUNDLE_VERSION:
        errors.append(
            f"バージョン {ROW_BUNDLE_VERSION} の推論パッケージには、1 件の配列の行 "
            "(row) を選ぶ入力が必要です。"
        )

    # バージョン 3 の役割, 出力の形, 正解, 繰り返しの手順と, バージョン 4 の 1 件の扱い
    errors.extend(check_kinds(info))
    errors.extend(check_procedure(info.get("procedure"), info))
    if info.get("items") is not None:
        if isinstance(version, int) and version < 4:
            errors.append(f"バージョン {version} の推論パッケージは items を持てません。")
        errors.extend(check_items(info["items"]))
    if version in (NOISE_BUNDLE_VERSION, TABLE_BUNDLE_VERSION):
        errors.extend(check_noise(info))
    output = info.get("output") if isinstance(info.get("output"), dict) else {}

    # CTC の空白の番号とバージョン 20 は必ずセットにする (知らない読む側が
    # 縮めずに文へ戻さないため)
    blank = output.get("blank") is not None
    if blank and version != CTC_BUNDLE_VERSION:
        errors.append(
            "CTC の空白の番号 (output.blank) を持つ推論パッケージはバージョン "
            f"{CTC_BUNDLE_VERSION} にしてください。"
        )
    elif not blank and version == CTC_BUNDLE_VERSION:
        errors.append(
            f"バージョン {CTC_BUNDLE_VERSION} の推論パッケージには、CTC の空白の"
            "番号 (output.blank) が必要です。"
        )

    # 時間の区間の出力の形とバージョン 21 は必ずセットにする (知らない読む側が
    # 区間に戻さずに読み違えないため)
    if (output.get("form") == "segments") != (
        version == SEGMENTS_BUNDLE_VERSION
    ):
        errors.append(
            f"出力の形 segments はバージョン {SEGMENTS_BUNDLE_VERSION} の推論"
            f"パッケージだけで、バージョン {SEGMENTS_BUNDLE_VERSION} の推論パッケージ"
            "の出力の形は segments だけです。"
        )

    # 音声の出力の形とバージョン 22 は必ずセットにする (音声を知らない古い
    # 読む側が, 形のエラーでなく, 読めないバージョンとして止まるように)
    if (output.get("form") == "audio") != (version == AUDIO_BUNDLE_VERSION):
        errors.append(
            f"出力の形 audio はバージョン {AUDIO_BUNDLE_VERSION} の推論"
            f"パッケージだけで、バージョン {AUDIO_BUNDLE_VERSION} の推論パッケージ"
            "の出力の形は audio だけです。"
        )

    # 数値の配列の出力の形とバージョン 23 も必ずセットにする
    if (output.get("form") == "array") != (version == ARRAY_BUNDLE_VERSION):
        errors.append(
            f"出力の形 array はバージョン {ARRAY_BUNDLE_VERSION} の推論"
            f"パッケージだけで、バージョン {ARRAY_BUNDLE_VERSION} の推論パッケージ"
            "の出力の形は array だけです。"
        )
    if (output.get("form") == "table") != (
        version == TABLE_BUNDLE_VERSION
    ) and info.get("format_version") not in FORMULA_VERSIONS:
        errors.append(
            f"出力の形 table はバージョン {TABLE_BUNDLE_VERSION} のノイズだけの推論パッケージ"
            f"だけで、バージョン {TABLE_BUNDLE_VERSION} の推論パッケージの出力の形は table "
            "だけです。"
        )
    if info.get("ready") is not None and version not in READY_VERSIONS:
        errors.append(
            f"ready がある推論パッケージはバージョン {READY_BUNDLE_VERSION} にしてください "
            f"(学習済みの埋め込みのグループ分けはバージョン {READY_GROUP_BUNDLE_VERSION} か "
            f"{READY_FAR_GROUP_BUNDLE_VERSION}、検索はバージョン "
            f"{SEARCH_BUNDLE_VERSION})。"
        )
    if version == READY_BUNDLE_VERSION:
        errors.extend(check_ready_info(info))
    if (output.get("form") == "ranking") != (version in RANKING_VERSIONS):
        errors.append(
            f"出力の形 ranking はバージョン {RANK_BUNDLE_VERSION} のランキングの推論パッケージとバージョン "
            f"{SEARCH_BUNDLE_VERSION} の検索の推論パッケージだけで、このバージョンの推論パッケージの出力"
            "の形は ranking だけです。"
        )
    if info.get("rank") is not None and version != RANK_BUNDLE_VERSION:
        errors.append(
            f"rank がある推論パッケージはバージョン {RANK_BUNDLE_VERSION} にしてください。"
        )
    if version == RANK_BUNDLE_VERSION:
        # ランキングの推論パッケージの決まりはランキングのモジュールが持つ
        from ml_inference.ranking import check_rank_info

        errors.extend(check_rank_info(info))
    if (output.get("form") == "cluster") != (version in GROUP_VERSIONS):
        errors.append(
            "出力の形 cluster はバージョン "
            f"{'、'.join(map(str, GROUP_VERSIONS))} のグループ分けの推論パッケージだけで、"
            "このバージョンの推論パッケージの出力の形は cluster だけです。"
        )
    if info.get("group") is not None and version not in GROUP_VERSIONS:
        errors.append(
            f"group がある推論パッケージはバージョン {GROUP_BUNDLE_VERSION} (学習済みの埋め込みは"
            f"バージョン {READY_GROUP_BUNDLE_VERSION}、遠さの上限を持てばバージョン "
            f"{FAR_GROUP_BUNDLE_VERSION} と {READY_FAR_GROUP_BUNDLE_VERSION})"
            " にしてください。"
        )
    if version in GROUP_VERSIONS:
        # 群分けの推論パッケージの決まりは群分けのモジュールが持つ
        from ml_inference.grouping import check_group_info

        errors.extend(check_group_info(info))
    if info.get("anomaly") is not None and version != ANOMALY_BUNDLE_VERSION:
        errors.append(
            f"anomaly がある推論パッケージはバージョン {ANOMALY_BUNDLE_VERSION} にしてください。"
        )
    if version == ANOMALY_BUNDLE_VERSION:
        # 異常の度合いの推論パッケージの決まりは異常のモジュールの役割
        from ml_inference.anomaly import check_anomaly_info

        errors.extend(check_anomaly_info(info))
    if (output.get("form") == "effect") != (version in EFFECT_VERSIONS):
        errors.append(
            f"出力の形 effect はバージョン {UPLIFT_BUNDLE_VERSION} と "
            f"{SINGLE_UPLIFT_BUNDLE_VERSION} の効果の推論パッケージとバージョン "
            f"{PRICE_BUNDLE_VERSION} の値段の推論パッケージだけで、このバージョンの推論パッケージの出力の"
            "形は effect だけです。"
        )
    if info.get("uplift") is not None and version not in UPLIFT_VERSIONS:
        errors.append(
            f"uplift がある推論パッケージはバージョン {UPLIFT_BUNDLE_VERSION} か "
            f"{SINGLE_UPLIFT_BUNDLE_VERSION} にしてください。"
        )
    if version in UPLIFT_VERSIONS:
        # 効果の推論パッケージの決まりは効果のモジュールの役割
        from ml_inference.uplift import check_uplift_info

        errors.extend(check_uplift_info(info))
    if info.get("price") is not None and version != PRICE_BUNDLE_VERSION:
        errors.append(
            f"price がある推論パッケージはバージョン {PRICE_BUNDLE_VERSION} にしてください。"
        )
    if version == PRICE_BUNDLE_VERSION:
        # 値段の推論パッケージの決まりは値段のモジュールの役割
        from ml_inference.price import check_price_info

        errors.extend(check_price_info(info))
    if info.get("demand") is not None and version != DEMAND_BUNDLE_VERSION:
        errors.append(
            f"demand がある推論パッケージはバージョン {DEMAND_BUNDLE_VERSION} にしてください。"
        )
    if version == DEMAND_BUNDLE_VERSION:
        # 需要の推論パッケージの決まりは需要のモジュールの役割
        from ml_inference.demand import check_demand_info

        errors.extend(check_demand_info(info))
    if info.get("search") is not None and version != SEARCH_BUNDLE_VERSION:
        errors.append(
            f"search がある推論パッケージはバージョン {SEARCH_BUNDLE_VERSION} にしてください。"
        )
    if version == SEARCH_BUNDLE_VERSION:
        # 検索の推論パッケージの決まりは検索のモジュールの役割
        from ml_inference.search import check_search_info

        errors.extend(check_search_info(info))
    if (info.get("language") is None) == (version in LANGUAGE_VERSIONS):
        errors.append(
            "language とバージョン "
            f"{' か '.join(map(str, LANGUAGE_VERSIONS))} は、必ず一緒に書いて"
            "ください。"
        )
    if info.get("language") is not None:
        # 言語モデルの推論パッケージの決まりは言語モデルのモジュールの役割
        from ml_inference.language import check_language

        errors.extend(check_language(
            info["language"], version == JOINED_LANGUAGE_VERSION
        ))

    return errors


def form_version(output: dict, inputs: dict) -> int:
    """
    バージョン 1 のデータセットの推論パッケージの, 出力の形と入力の行の
    選び方で決まるバージョンを返す関数

    Parameters
    ----------
    output: dict
        出力の形 (form と blank を読む)
    inputs: dict
        モデルの入力ごとの出どころ

    Returns
    ----------
    version: int
        数値の配列は 23, 音声は 22, 時間の区間は 21, CTC の空白の番号が
        あれば 20, 行を選ぶ入力があれば 19, 他は 3
    """
    forms = {"array": ARRAY_BUNDLE_VERSION, "audio": AUDIO_BUNDLE_VERSION,
             "segments": SEGMENTS_BUNDLE_VERSION}
    if output.get("form") in forms:
        version = forms[output["form"]]
    elif output.get("blank") is not None:
        version = CTC_BUNDLE_VERSION
    elif any(isinstance(item, dict) and item.get("row") is not None
             for item in inputs.values()):
        version = ROW_BUNDLE_VERSION
    else:
        version = COLUMN_BUNDLE_VERSION

    return version


def check_row(name: str, item: dict) -> list[str]:
    """
    入力の row (1 件の配列の行) と tokenizer (番号にした tokenizer) を
    確認する関数

    Parameters
    ----------
    name: str
        入力の名前
    item: dict
        入力の出どころ (inference.yaml の inputs の 1 つ)

    Returns
    ----------
    errors: list[str]
        エラーの文 (無ければ空)
    """
    # row は items の 1 件の配列の 0 番目の軸を選ぶ 0 以上の整数
    errors = []
    row = item.get("row")
    if row is not None and (
        not isinstance(row, int) or isinstance(row, bool) or row < 0
    ):
        errors.append(f"inputs.{name}.row は 0 以上の整数にしてください。")
    elif row is not None and item.get("source", "items") != "items":
        errors.append(f"inputs.{name}.row は source が items の入力だけに書けます。")
    material = item.get("material")
    if material is not None and (
        not isinstance(material, str) or item.get("source", "items") != "items"
    ):
        errors.append(
            f"inputs.{name}.material は source が items の入力の、入力データの名前に"
            "してください。"
        )

    # tokenizer はモデルの名前 (model) と revision の辞書
    tokenizer = item.get("tokenizer")
    if tokenizer is not None and (
        not isinstance(tokenizer, dict)
        or not isinstance(tokenizer.get("model"), str)
        or not isinstance(tokenizer.get("revision"), (str, type(None)))
    ):
        errors.append(
            f"inputs.{name}.tokenizer は model (文字列) と revision (文字列"
            "か null) の辞書にしてください。"
        )

    return errors


def scale_size(value: Any) -> Optional[int]:
    """
    目的の値の標準化の値が数か数の並びかと, 並びの長さを返す関数

    Parameters
    ----------
    value: Any
        center か scale の値

    Returns
    ----------
    size: Optional[int]
        数なら 0, 数の並びならその長さ, どちらでもなければ None
    """
    # 真偽値は数にしない
    items = value if isinstance(value, list) else [value]
    if not items or not all(
        isinstance(v, (int, float)) and not isinstance(v, bool)
        for v in items
    ):
        return None
    size = len(items) if isinstance(value, list) else 0

    return size


def check_target_scale(scale: Any) -> list[str]:
    """
    目的の値の標準化 (model.target_scale) の形を確かめる関数

    Parameters
    ----------
    scale: Any
        center と scale の辞書 (正解の列が複数なら, 列ごとの数の並び)

    Returns
    ----------
    errors: list[str]
        形のエラー
    """
    # 数か, 同じ長さの数の並び
    sizes = [scale_size(scale.get(k)) if isinstance(scale, dict) else None
             for k in ("center", "scale")]
    errors = [] if None not in sizes and sizes[0] == sizes[1] else [
        "model.target_scale は center と scale の数 (正解の列が複数なら"
        "同じ長さの数の並び) にしてください。"
    ]

    return errors


def check_ready_info(info: dict) -> list[str]:
    """
    学習済みのモデルの推論パッケージ (バージョン 6) の形を確かめる関数

    Parameters
    ----------
    info: dict
        inference.yaml の中身

    Returns
    ----------
    errors: list[str]
        エラーの一覧 (無ければ空)
    """
    # ready が要り, データセット, items, 手順を持たない
    if info.get("ready") is None:
        return [f"バージョン {READY_BUNDLE_VERSION} の推論パッケージには ready (学習済みのモデル"
                "の出どころと前処理) が必要です。"]
    errors = check_ready(info["ready"])
    held = [k for k in ("dataset", "items", "procedure", "decision",
                        "check", "uncertainty", "target")
            if info.get(k) is not None]
    if held:
        errors.append(
            f"学習済みのモデルの推論パッケージの {'、'.join(held)} は null にしてください "
            "(データセットと正解が無く、学習しないため)。"
        )

    # 出力は種類の名前の表を持つ分類か幅の決まった埋め込み, 入力は画像,
    # 重みは出どころから
    output = info.get("output") if isinstance(info.get("output"), dict) else {}
    classes = output.get("classes")
    shape = output.get("shape")
    if output.get("form") not in READY_FORMS:
        errors.append(
            f"学習済みのモデルの推論パッケージの出力の形は {'、'.join(READY_FORMS)} だけ"
            "です。"
        )
    elif output["form"] == "vector":
        if not (isinstance(shape, list) and len(shape) == 1 and isinstance(
            shape[0], int
        ) and not isinstance(shape[0], bool) and shape[0] >= 1):
            errors.append(
                "学習済みのモデルの埋め込みの推論パッケージの output.shape は [埋め込みの"
                "幅] にしてください。"
            )
        if classes is not None:
            errors.append(
                "学習済みのモデルの埋め込みの推論パッケージは output.classes を持てません。"
            )
        if info.get("conclusion"):
            errors.append(
                "学習済みのモデルの埋め込みの推論パッケージは結論の決め方の既定値を持てま"
                "せん。"
            )
    elif not isinstance(classes, list) or not classes or not all(
        isinstance(c, str) for c in classes
    ) or len(set(classes)) != len(classes):
        errors.append(
            "学習済みのモデルの推論パッケージの output.classes は重ならない種類の名前の"
            "並びにしてください。"
        )
    inputs = info.get("inputs") if isinstance(info.get("inputs"), dict) else {}
    if any(isinstance(item, dict) and item.get("source", "items") != "items"
           for item in inputs.values()):
        errors.append("学習済みのモデルの推論パッケージの入力の source は items だけです。")
    model = info.get("model") if isinstance(info.get("model"), dict) else {}
    if model.get("target_scale") is not None:
        errors.append("学習済みのモデルの推論パッケージは model.target_scale を持てません。")
    errors.extend(check_sourced(model))

    return errors


def check_sourced(model: dict) -> list[str]:
    """
    学習済みのモデルの重みが出どころから読む記録かを確かめる関数

    Parameters
    ----------
    model: dict
        inference.yaml の model

    Returns
    ----------
    errors: list[str]
        エラーの一覧 (無ければ空)
    """
    # 重みは写さず, 全てのノードを出どころから
    errors = []
    records = model.get("pretrained")
    if not isinstance(records, list) or not records or not all(
        isinstance(r, dict) and r.get("place") == "source" for r in records
    ):
        errors.append(
            "学習済みのモデルの推論パッケージの model.pretrained は、出どころから読む "
            "(place: source) ノードの記録にしてください。"
        )

    return errors


def check_noise(info: dict) -> list[str]:
    """
    雑音だけの推論パッケージ (バージョン 5 と, 表の出力のバージョン 7) の形を確かめる関数

    Parameters
    ----------
    info: dict
        inference.yaml の中身

    Returns
    ----------
    errors: list[str]
        エラーの一覧 (無ければ空)
    """
    # データセットと items を持たず, 雑音から始まる手順だけ
    errors = []
    version = info.get("format_version")
    if info.get("dataset") is not None:
        errors.append(
            f"バージョン {version} の推論パッケージは dataset を持てません "
            "(ノイズだけの推論パッケージだけを書くバージョン)。"
        )
    if info.get("items") is not None:
        errors.append(f"バージョン {version} の推論パッケージは items を持てません。")
    procedure = info.get("procedure")
    name = procedure.get("name") if isinstance(procedure, dict) else None
    if name is None:
        errors.append("ノイズだけの推論パッケージには procedure (ノイズから始まる手順) が"
                      "必要です。")
    elif str(name) in PROCEDURES and PROCEDURES[str(name)].start != "noise":
        errors.append(
            f"ノイズだけの推論パッケージの手順 {name} はノイズから始まる手順にしてください。"
        )

    # 入力は手順の中身と時刻だけ (書かない入力は中身)
    inputs = info.get("inputs") if isinstance(info.get("inputs"), dict) else {}
    others = [
        str(name) for name, item in inputs.items()
        if isinstance(item, dict)
        and item.get("source", "state") not in NOISE_SOURCES
    ]
    if others:
        errors.append(
            f"ノイズだけの推論パッケージの入力 {'、'.join(others)} は source を "
            f"{'、'.join(NOISE_SOURCES)} にしてください (データの入力は"
            "持てません)。"
        )
    if (info.get("conclusion") or {}) or info.get("decision"):
        errors.append("ノイズだけの推論パッケージは結論の決め方と意思決定の既定値を"
                      "持てません。")
    if (info.get("model") or {}).get("target_scale") is not None:
        errors.append("ノイズだけの推論パッケージは model.target_scale を持てません。")
    held = [k for k in ("check", "uncertainty", "target")
            if info.get(k) is not None]
    if held:
        errors.append(
            f"ノイズだけの推論パッケージの {'、'.join(held)} は null にしてください "
            "(比べる正解が無いため)。"
        )

    return errors


def check_kinds(info: dict) -> list[str]:
    """
    役割, 出力の形, 正解の種類と出どころの形を確かめる関数

    Parameters
    ----------
    info: dict
        inference.yaml の中身

    Returns
    ----------
    errors: list[str]
        エラーの一覧 (無ければ空)
    """
    # 役割
    errors = []
    role = info.get("role")
    if role is not None and role not in ROLES:
        errors.append(f"role は {'、'.join(ROLES)} のどれかにしてください。")

    # 出力の形と形ごとの欄
    output = info.get("output")
    if output is not None:
        if not isinstance(output, dict) or output.get("form") not in FORMS:
            errors.append(
                f"output.form は {'、'.join(FORMS)} のどれかにしてください。"
            )
            output = {}
        form = output.get("form")
        kind = (info.get("model") or {}).get("kind") if isinstance(
            info.get("model"), dict
        ) else None
        if form in FORM_KINDS and kind is not None and (
            kind not in FORM_KINDS[form]
        ):
            errors.append(
                f"model.kind {kind} は出力の形 {form} に使えません "
                f"({'、'.join(FORM_KINDS[form])})。"
            )
        quantiles = output.get("quantiles")
        if form == "distribution" and not (
            isinstance(quantiles, list) and quantiles
            and all(is_level(q) for q in quantiles)
            and all(a < b for a, b in zip(quantiles, quantiles[1:]))
        ):
            errors.append(
                "output.quantiles は 0 から 1 の間の小さい順の数の並びに"
                "してください。"
            )
        shape = output.get("shape")
        if shape is not None and not (
            isinstance(shape, list) and shape and all(
                isinstance(v, int) and not isinstance(v, bool) and v > 0
                for v in shape
            )
        ):
            errors.append("output.shape は正の整数の並びにしてください。")
        blank = output.get("blank")
        if blank is not None and form != "text":
            errors.append("output.blank は出力の形 text だけに使えます。")
        elif blank is not None and (
            isinstance(blank, bool) or not isinstance(blank, int)
            or blank < 0
        ):
            errors.append(
                "output.blank (CTC の空白の番号) は 0 以上の整数にして"
                "ください。"
            )
        if form == "table":
            errors.extend(check_table_output(output))
        elif output.get("columns") is not None:
            errors.append("output.columns は出力の形 table だけに使えます。")
        if form == "segments":
            # 区間に戻す 4 つの設定は省けない (作るときに既定を書く)
            errors.extend(check_segment_settings(
                output.get("classes"), output.get("step"),
                output.get("threshold"), output.get("min_seconds"),
                "output."
            ))
        elif any(
            output.get(name) is not None
            for name in ("step", "threshold", "min_seconds")
        ):
            errors.append(
                "output.step、output.threshold、output.min_seconds は出力の形 "
                "segments だけに使えます。"
            )
        if form == "array":
            model = info.get("model")
            errors.extend(check_array_output(
                output, model.get("target_scale")
                if isinstance(model, dict) else None
            ))

    # 正解の種類と出どころ
    target = info.get("target")
    if target is not None:
        if not isinstance(target, dict) or not isinstance(
            target.get("kind"), str
        ):
            errors.append("target は kind (文字) がある辞書にしてください。")
        elif target.get("origin") is not None:
            origin = target["origin"]
            if not isinstance(origin, dict) or origin.get("type") not in (
                ORIGIN_TYPES
            ):
                errors.append(
                    "target.origin.type は "
                    f"{'、'.join(ORIGIN_TYPES)} のどれかにしてください。"
                )

    return errors


def check_table_output(output: dict) -> list[str]:
    """
    表の出力の形の列の符号化と 1 件の形を確かめる関数

    Parameters
    ----------
    output: dict
        inference.yaml の output (form が table)

    Returns
    ----------
    errors: list[str]
        エラーの一覧 (無ければ空)
    """
    # 列の符号化と, 1 件の形が符号化した行の幅か
    errors = check_table_columns(output.get("columns"))
    if errors:
        return errors
    width = table_width(output["columns"])
    if output.get("shape") != [width]:
        errors.append(
            f"表の出力の output.shape はエンコード後の列数 [{width}] にして"
            "ください。"
        )

    return errors


def is_level(value: Any) -> bool:
    """
    分位点の水準 (0 と 1 の間の数) かを確かめる関数

    Parameters
    ----------
    value: Any
        確かめる値

    Returns
    ----------
    result: bool
        0 より大きく 1 より小さい数なら True
    """
    # 真偽値を除いた数
    result = isinstance(value, (int, float)) and not isinstance(
        value, bool
    ) and 0 < value < 1

    return result


def check_procedure(procedure: Any, info: dict) -> list[str]:
    """
    繰り返しの手順の設定と, 手順の中身と時刻の入力を確かめる関数

    Parameters
    ----------
    procedure: Any
        inference.yaml の procedure
    info: dict
        inference.yaml の中身

    Returns
    ----------
    errors: list[str]
        エラーの一覧 (無ければ空)
    """
    # 手順の中身と時刻の入力の数
    inputs = info.get("inputs") if isinstance(info.get("inputs"), dict) else {}
    sources = [
        item.get("source") for item in inputs.values()
        if isinstance(item, dict)
    ]
    errors: list[str] = []
    if procedure is None:
        if "state" in sources or "time" in sources:
            errors.append("入力の state と time は procedure が必要です。")
        return errors

    # 時間の区間は 1 回の推論の刻みごとの logits から戻し, 音声と数値の配列は
    # 1 回の推論の出力なので, 手順を持たない
    output = info.get("output") if isinstance(info.get("output"), dict) else {}
    if output.get("form") in ("segments", "audio", "array"):
        errors.append(
            f"出力の形 {output['form']} の推論パッケージは繰り返しの手順 "
            "(procedure) を持てません。"
        )
        return errors
    if not isinstance(procedure, dict):
        errors.append("procedure は name、steps、seed の辞書にしてください。")
        return errors

    # 名前は登録簿に, 回数と種は整数, 設定は手順の引数
    name = procedure.get("name")
    try:
        found = get_procedure(str(name))
    except KeyError as error:
        errors.append(str(error.args[0]))
        return errors
    steps = procedure.get("steps")
    if not isinstance(steps, int) or isinstance(steps, bool) or steps < 1:
        errors.append("procedure.steps は 1 以上の整数にしてください。")
    seed = procedure.get("seed")
    if not isinstance(seed, int) or isinstance(seed, bool):
        errors.append("procedure.seed は整数にしてください。")
    options = procedure.get("options") or {}
    known = option_names(str(name))
    if not isinstance(options, dict):
        errors.append("procedure.options は辞書にしてください。")
    elif known is not None:
        unknown = [k for k in options if k not in known]
        if unknown:
            errors.append(
                f"procedure.options の {'、'.join(map(str, unknown))} は "
                f"{name} の設定にありません "
                f"({'、'.join(known) or '設定の無い手順'})。"
            )
    extra = [k for k in procedure if k not in ("name", "steps", "seed",
                                               "options")]
    if extra:
        errors.append(
            f"procedure の {'、'.join(map(str, extra))} は知らない項目です。"
        )

    # 中身の入力は 1 つ, 時刻は時刻を使う手順だけ
    if sources.count("state") != 1:
        errors.append("procedure を使う推論パッケージは source が state の入力を 1 つ"
                      "持ってください。")
    if "time" in sources and not found.time:
        errors.append(f"手順 {name} は時刻を渡さないので time の入力を使えません。")
    if found.time and sources.count("time") != 1:
        errors.append(f"手順 {name} には、source が time の入力が 1 つ必要です。")
    if found.start == "noise" and not output.get("shape"):
        errors.append(
            f"手順 {name} はノイズから始まるので output.shape (1 件の形) が"
            "必要です。"
        )

    # 手順の始まりと出力の形の組 (雑音からは配列, 番号の並びからは文)
    form = output.get("form")
    if form is not None and found.start == "noise" and form in (
        "class", "value", "distribution", "position", "text"
    ):
        errors.append(f"ノイズから始まる手順 {name} は出力の形 {form} に"
                      "使えません。")
    if form is not None and found.start == "given" and form != "text":
        errors.append(f"番号の並びから始まる手順 {name} は出力の形 text に"
                      "だけ使えます。")
    if isinstance(options, dict):
        errors.extend(check_options(str(name), options, steps))

    return errors


def check_options(name: str, options: dict, steps: Any) -> list[str]:
    """
    組み込みの手順の設定の値を確かめる関数

    Parameters
    ----------
    name: str
        手順の名前
    options: dict
        手順の設定
    steps: Any
        繰り返しの回数

    Returns
    ----------
    errors: list[str]
        エラーの一覧 (無ければ空)
    """
    # 数の設定の型と範囲
    errors = []
    numbers = {
        "train_steps": 1, "beta_start": 0, "beta_end": 0, "eta": 0,
        "t_start": None, "t_end": None, "temperature": 0,
    }
    for key, low in numbers.items():
        if key not in options:
            continue
        value = options[key]
        if not isinstance(value, (int, float)) or isinstance(value, bool):
            errors.append(f"procedure.options.{key} は数にしてください。")
        elif key == "train_steps" and not isinstance(value, int):
            errors.append("procedure.options.train_steps は整数にしてください。")
        elif low is not None and (
            value < low or (key == "temperature" and value == 0)
        ):
            errors.append(f"procedure.options.{key} が範囲の外です。")
    eos = options.get("eos")
    if eos is not None and (not isinstance(eos, int) or isinstance(eos,
                                                                   bool)):
        errors.append("procedure.options.eos は整数にしてください。")
    for key in ("suppress", "begin_suppress"):
        listed = options.get(key)
        if listed is not None and (
            not isinstance(listed, list) or not all(
                isinstance(v, int) and not isinstance(v, bool) and v >= 0
                for v in listed
            )
        ):
            errors.append(
                f"procedure.options.{key} は 0 以上の整数の並びにしてください。"
            )
        elif listed and isinstance(eos, int) and eos in listed and (
            key == "suppress"
        ):
            errors.append(
                "procedure.options.suppress に終わりの番号 (eos) を入れないで"
                "ください (文が終わらなくなります)。"
            )
    limit = options.get("train_steps", 1000)
    if name == "ddim" and isinstance(steps, int) and isinstance(
        limit, (int, float)
    ) and steps > limit:
        errors.append("ddim の steps は train_steps 以下にしてください。")

    return errors


def check_pretrained(records: Any) -> list[str]:
    """
    学習済みの重みの置き方の記録の形を確かめる関数

    Parameters
    ----------
    records: Any
        inference.yaml の model.pretrained

    Returns
    ----------
    errors: list[str]
        エラーの一覧 (無ければ空)
    """
    # ノードの名前, 置き方, 出どころから読むものは hash
    errors: list[str] = []
    if not isinstance(records, list):
        errors.append("model.pretrained はノードごとの記録の並びにして"
                      "ください。")
        return errors
    for record in records:
        if not isinstance(record, dict) or not record.get("node") or (
            record.get("place") not in PLACES
        ):
            errors.append(
                "model.pretrained の記録は node と place "
                f"({'、'.join(PLACES)}) がある辞書にしてください。"
            )
        elif record["place"] == "source" and not record.get("sha256"):
            errors.append(
                f"model.pretrained の {record['node']} は sha256 が必要です。"
            )

    return errors


def load_bundle(path: Union[str, Path]) -> Bundle:
    """
    推論の推論パッケージを読み込む関数

    Parameters
    ----------
    path: Union[str, Path]
        推論パッケージのディレクトリ (inference.yaml を持つ)

    Returns
    ----------
    bundle: Bundle
        推論パッケージ (モデルは使うときに組み立てる)

    Raises
    ----------
    FileNotFoundError
        inference.yaml が無い場合
    ValueError
        新しいバージョンの場合と, 中身にエラーがある場合 (登録されていない部品は
        子の UnregisteredUnitError)
    """
    # 説明とバージョン
    root = Path(path).expanduser().resolve()
    file = root / "inference.yaml"
    if not file.is_file():
        raise FileNotFoundError(f"{root} に inference.yaml がありません。")
    info = yaml.safe_load(file.read_text(encoding="utf-8"))
    version = info.get("format_version") if isinstance(info, dict) else None
    if isinstance(version, int) and version > BUNDLE_FORMAT_VERSION:
        raise ValueError(
            f"format_version {version} の推論パッケージは、このライブラリ (バージョン "
            f"{BUNDLE_FORMAT_VERSION} まで) では読めません。"
        )
    errors = check_info(info)
    if errors:
        raise ValueError("inference.yaml のエラー: " + "".join(errors))

    # モデルの定義 (部品は登録簿から引くだけ. 名前から何も読み込まない)
    # と前処理 (データセットの説明とレシピ)
    if info.get("model") is None:
        # 距離に基づく度合いの推論パッケージはモデル無し
        spec: dict = {"name": None, "inputs": {}, "outputs": {}}
    else:
        spec = load_spec(inside(root, str(info["model"]["spec"])))
        check_units(spec)
    if info.get("dataset") is None:
        # 雑音だけの推論パッケージと学習済みのモデルの推論パッケージは説明とレシピが空の
        # データセット
        dataset = Dataset(path=root, info={}, frames={}, recipe={})
        if info.get("language") is not None:
            # 渡す文は, 文のデータセットの推論パッケージと同じように読む
            named = {"text_column": info["language"]["column"]}
            dataset.info.update(kind="text", **named, source={
                "loader": None, "options": dict(named)
            })
    else:
        data_dir = inside(root, str(info["dataset"]))
        dataset = read_dataset(data_dir, frames=False)
    unknown = [
        name for name in (info.get("inputs") or {})
        if name not in spec["inputs"]
    ]
    if unknown:
        raise ValueError(
            f"inputs の {'、'.join(unknown)} はモデルの入力にありません "
            f"(入力: {'、'.join(spec['inputs'])})。"
        )
    bundle = Bundle(path=root, info=info, dataset=dataset, spec=spec)
    drop_old_records(bundle)
    if info.get("model") is not None and not bundle.weights_path.is_file():
        raise FileNotFoundError(
            f"重み {bundle.weights_path} がありません (実験のディレクトリを"
            "動かしたか消した場合は、推論パッケージを作り直してください)。"
        )
    kind = (info.get("model") or {}).get("kind")
    form = bundle.form
    if info.get("output") is None:
        classify = bundle.task == "classification"
        if kind is not None and (kind == "value") == classify:
            raise ValueError(
                f"model.kind {kind} は {bundle.task} に使えません (分類は "
                "logits か probabilities、回帰と予測は value)。"
            )
    elif form in FORM_TASKS and not (
        bundle.from_anomaly or bundle.from_demand
    ) and (
        bundle.task not in FORM_TASKS[form]
    ):
        raise ValueError(
            f"出力の形 {form} は {bundle.task or 'タスクの無い'} の"
            f"データセットに使えません ({'、'.join(FORM_TASKS[form])} だけ)。"
        )
    # 番号の並びから始まる手順は, 文を出す側の入力なら始まりの番号が要り,
    # 渡した並びの続きを書くなら文のデータセットが要る
    procedure = info.get("procedure")
    started = any(
        item["source"] == "state" and item["prepend"]
        for item in bundle.input_plan().values()
    )
    if bundle.state_start == "prepend" and not started:
        raise ValueError(
            f"手順 {procedure['name']} でデータを条件に文を出すには、source が"
            " state の入力に始まりの番号 (prepend) が必要です。"
        )
    if bundle.state_start == "items" and bundle.kind != "text":
        raise ValueError(
            f"手順 {procedure['name']} で source が state の入力だけを持つ"
            "推論パッケージは、渡した文の続きを書くので、文のデータセット"
            f"だけに使えます (今は {bundle.kind})。データを条件に文を出すには、"
            "データの入力を足し、state の入力に始まりの番号 (prepend) を"
            "書いてください。"
        )
    check_items_bundle(bundle)
    check_material_bundle(bundle)
    check_audio_bundle(bundle)
    check_formula_bundle(bundle, FORMULA_VERSIONS)
    if form == "array" and not bundle.from_formula:
        # 出力の欄が, 推論パッケージの中のデータセットの正解の配列と同じか
        # (複素数の型だけは, 欄が無ければ実数の意味になるので, 無いことも)
        known = array_output(dataset.info, bundle.output_info)
        if known.get("dtype") != bundle.output_info.get("dtype"):
            raise ValueError(
                "正解の配列が複素数なので、inference.yaml の output に dtype: "
                f"{known['dtype']} を書いてください。"
            )
    check_ready_spec(bundle)
    if bundle.from_rank:
        from ml_inference.ranking import check_rank_bundle

        check_rank_bundle(bundle)
    if bundle.from_group:
        from ml_inference.grouping import check_group_bundle

        check_group_bundle(bundle)
    if bundle.from_anomaly:
        from ml_inference.anomaly import check_anomaly_bundle

        check_anomaly_bundle(bundle)
    if bundle.from_uplift:
        from ml_inference.uplift import check_uplift_bundle

        check_uplift_bundle(bundle)
    if bundle.from_price:
        from ml_inference.price import check_price_bundle

        check_price_bundle(bundle)
    if bundle.from_demand:
        from ml_inference.demand import check_demand_bundle

        check_demand_bundle(bundle)
    if bundle.from_search:
        from ml_inference.search import check_search_bundle

        check_search_bundle(bundle)
    if info.get("calibrate") is not None:
        classes = bundle.classes if (
            bundle.form == "class" and not bundle.from_ready
        ) else None
        errors = check_calibrate(info["calibrate"], classes)
        if errors:
            raise ValueError("inference.yaml のエラー: " + "".join(errors))
    names = set(node_items(spec))
    for record in (info.get("model") or {}).get("pretrained") or []:
        if record["node"] not in names:
            raise ValueError(
                f"model.pretrained の {record['node']} はモデルの定義の"
                "ノードにありません。"
            )

    # 前処理と重みのモデルの比べ (違えば止め, リビジョンを確かめられないときと
    # transformers のバージョンが違うときは警告)
    if info.get("model") is not None:
        found = source_warnings(
            spec, getattr(dataset, "recipe", None) or {},
            info["model"].get("pretrained"), list(info.get("notes") or [])
        )
        bundle.cache["source_warnings"] = found
        bundle.cache["pretrained_warnings"] = list(found)

    return bundle


def check_ready_spec(bundle: Bundle) -> None:
    """
    学習済みのモデルの推論パッケージの ready と定義のノードが合うかを確かめる関数

    Parameters
    ----------
    bundle: Bundle
        読んだ推論パッケージ

    Returns
    ----------
    None

    Raises
    ----------
    ValueError
        定義に model のノードが無い場合と, ノードの params の name と
        weights が ready の model と weights と違う場合
    """
    # 記録した出どころと, 組み立てて読む重みを同じに
    if not bundle.from_ready:
        return
    ready = bundle.info["ready"]
    node = (bundle.spec.get("nodes") or {}).get("model")
    params = (node.get("params") or {}) if isinstance(node, dict) else {}
    if not isinstance(node, dict):
        raise ValueError("学習済みのモデルの推論パッケージの定義に model のノードが"
                         "ありません。")
    for key, name in (("model", "name"), ("weights", "weights")):
        if params.get(name) != ready[key]:
            raise ValueError(
                f"ready.{key} の {ready[key]} が定義の model のノードの "
                f"{name} ({params.get(name)}) と違います。"
            )


def check_audio_bundle(bundle: Bundle) -> None:
    """
    出力の形 audio の推論パッケージが, 音声のデータセットとサンプリング周波数
    を持つかを確かめる関数

    Parameters
    ----------
    bundle: Bundle
        読んだ推論パッケージ

    Returns
    ----------
    None

    Raises
    ----------
    ValueError
        出力の形 audio の推論パッケージのデータセットが音声でない場合と,
        レシピに resample が無い場合 (出力の欄に周波数を書いた式を除く)
    """
    # 出力の波形を書くサンプリング周波数はレシピの resample から. 周波数を書いた
    # 式の音は, 画像や雑音から作ることもある
    if bundle.form != "audio" or kept_sound(bundle) is not None:
        return
    kind = bundle.dataset.info.get("kind")
    if kind != "audio":
        raise ValueError(
            "音声の出力の形 (audio) は、音声のデータセットから作る推論"
            f"パッケージだけに使えます (今のデータセットの種類は {kind})。"
        )
    if bundle.audio_rate is None:
        raise ValueError(
            "出力の形 audio の推論パッケージには、1 件ごとの前処理に "
            "resample (サンプリング周波数をそろえる手順) のあるレシピが"
            "必要です (出力の音声を同じ周波数で書くため)。"
        )


def check_material_bundle(bundle: Bundle) -> None:
    """
    入力データを 2 つ以上持つデータセットの推論パッケージの, バージョンと入力の
    入力データの名前を確かめる関数

    Parameters
    ----------
    bundle: Bundle
        読んだ推論パッケージ

    Returns
    ----------
    None

    Raises
    ----------
    ValueError
        バージョン 24 とデータセットの入力データの数が合わない場合, バージョン 25 と
        データセットの配列の型が合わない場合と, 入力の material がデータ
        セットの足した入力データに無い場合
    """
    # 式の推論パッケージは, 入力データの数と配列の型によらずバージョン 26, 27, 29
    version = bundle.info.get("format_version")
    if version in FORMULA_VERSIONS:
        check_material_names(bundle)
        return

    # 複素数の配列を持つデータセットとバージョン 25 は組
    if any(complex_sides(bundle.dataset.info)) != (
        version == COMPLEX_BUNDLE_VERSION
    ):
        raise ValueError(
            "入力か正解の配列が複素数のデータセットの推論パッケージは、"
            f"バージョン {COMPLEX_BUNDLE_VERSION} にしてください。実数だけの"
            "データセットの推論パッケージは、バージョン "
            f"{COMPLEX_BUNDLE_VERSION} にできません。"
        )

    # 入力データを 2 つ以上持つデータセットとバージョン 24 は組 (複素数ならバージョン
    # 25 のまま)
    if version != COMPLEX_BUNDLE_VERSION and (
        bool(bundle.dataset.info.get("materials"))
        != (version == MATERIAL_BUNDLE_VERSION)
    ):
        raise ValueError(
            "入力データを 2 つ以上持つデータセットの推論パッケージは、バージョン "
            f"{MATERIAL_BUNDLE_VERSION} にしてください。入力データが 1 つのデータ"
            f"セットの推論パッケージは、バージョン {MATERIAL_BUNDLE_VERSION} に"
            "できません。"
        )
    check_material_names(bundle)


def check_material_names(bundle: Bundle) -> None:
    """
    入力が指す入力データが, データセットの足した入力データにあるかを確かめる関数

    Parameters
    ----------
    bundle: Bundle
        読んだ推論パッケージ

    Returns
    ----------
    None

    Raises
    ----------
    ValueError
        入力の material がデータセットの足した入力データに無い場合
    """
    unknown = [
        name for name, item in bundle.input_plan().items()
        if item.get("material") is not None
        and item["material"] not in bundle.added_materials
    ]
    if unknown:
        raise ValueError(
            f"入力 {'、'.join(unknown)} の material が、データセットの足した入力データに"
            f"ありません ({'、'.join(bundle.added_materials)} のどれかにして"
            "ください)。"
        )


def check_items_bundle(bundle: Bundle) -> None:
    """
    推論パッケージのバージョン, items, データセットのバージョンと出力の形が食い違わないかを確かめる
    関数

    Parameters
    ----------
    bundle: Bundle
        読んだ推論パッケージ

    Returns
    ----------
    None

    Raises
    ----------
    ValueError
        バージョン 2 のデータセットの推論パッケージが items を持たない場合と, その逆, 出力
        の形や項目が合わない場合
    """
    # バージョン 2 と 3 のデータセット と items とバージョン 4 は組
    info = bundle.info
    items = info.get("items")
    data_version = bundle.dataset.info.get("format_version")
    if (data_version in ITEMS_FORMAT_VERSIONS) != (items is not None):
        raise ValueError(
            "バージョン 2 と 3 のデータセットの推論パッケージには items が必要です。"
            "バージョン 1 のデータセットの推論パッケージは items を持てません。"
        )
    if items is None and info.get("format_version") == ITEMS_BUNDLE_VERSION:
        raise ValueError(
            f"バージョン {ITEMS_BUNDLE_VERSION} の推論パッケージには items (バージョン 2 のデータ"
            "セットの 1 件の扱い) が必要です。"
        )
    if items is None:
        return
    if info.get("format_version") != ITEMS_BUNDLE_VERSION:
        raise ValueError(
            f"items がある推論パッケージはバージョン {ITEMS_BUNDLE_VERSION} にしてください。"
        )
    if bundle.form not in ITEM_FORMS:
        raise ValueError(
            f"バージョン 2 のデータセットの推論パッケージの出力の形は {'、'.join(ITEM_FORMS)}"
            f" だけです (今は {bundle.form})。"
        )

    # 項目の名前と種類 (データセットのコピーの entries)
    entries = bundle.dataset.info.get("entries") or {}
    for key in ("input", "target"):
        name = items.get(key)
        if name is not None and name not in entries:
            raise ValueError(
                f"items.{key} の {name} はデータセットの項目にありません。"
            )
    kind = entries[items["input"]].get("kind")
    if PREPARE_KINDS[items["prepare"]] != kind:
        raise ValueError(
            f"扱い方 {items['prepare']} は入力の項目の種類 {kind} に使え"
            "ません。"
        )
    if bundle.form == "mask" and not items.get("values"):
        raise ValueError("領域の推論パッケージの items には values が必要です。")


def check_entries(info: dict) -> None:
    """
    バージョン 2 のデータセットの説明の項目が読める形かを確かめる関数

    推論パッケージのコピーは件の表を持たないので, load_items の代わりに説明だけを見る

    Parameters
    ----------
    info: dict
        バージョン 2 の dataset.yaml の中身

    Returns
    ----------
    None

    Raises
    ----------
    ValueError
        項目が無い場合と, 知らない置き方の項目がある場合
    """
    # 項目の辞書と置き方 (知らない置き方は読み違えないよう止まる)
    entries = info.get("entries")
    if not isinstance(entries, dict) or not entries:
        raise ValueError("dataset.yaml に entries がありません。")
    for name, spec in entries.items():
        placement = spec.get("placement") if isinstance(spec, dict) else None
        if placement not in PLACEMENTS:
            raise ValueError(
                f"項目 {name} の置き方 {placement} は、入っている ML-EDA "
                f"では読めません ({'、'.join(PLACEMENTS)} だけ)。"
            )


def read_dataset(
    path: Path, frames: bool
) -> Union[Dataset, ItemDataset]:
    """
    ML-EDA のデータセットの説明とレシピを読む関数

    Parameters
    ----------
    path: Path
        dataset.yaml (とバージョン 1 は recipe.yaml) を持つディレクトリ
    frames: bool
        分割の表 (バージョン 2 と 3 は件の表) も読むか (推論パッケージの中のコピーには表が
        無い)

    Returns
    ----------
    dataset: Union[Dataset, ItemDataset]
        データセット (表まで読むバージョン 2 と 3 は ItemDataset, バージョン 5 は
        値まで読む GraphDataset. コピーはバージョンに依らず, 説明だけの Dataset
        で, バージョン 2 と 3 のレシピは空)

    Raises
    ----------
    FileNotFoundError
        dataset.yaml が無い場合
    """
    # バージョンを見て, 表まで要る場合は ML-EDA の読み込み (バージョンの確認も含む)
    if not (path / "dataset.yaml").is_file():
        raise FileNotFoundError(f"{path} に dataset.yaml がありません。")
    info = yaml.safe_load((path / "dataset.yaml").read_text(encoding="utf-8"))
    version = info.get("format_version") if isinstance(info, dict) else None
    if frames:
        dataset = load_items(path) if version in ITEMS_FORMAT_VERSIONS else (
            load_dataset(path)
        )
        return dataset

    # バージョン 2 と 3 のコピーは説明だけ (読めるバージョンと項目の置き方の確認は ML-EDA)
    if version in ITEMS_FORMAT_VERSIONS:
        check_entries(info)
        dataset = Dataset(path=path, info=info, frames={}, recipe={})
        return dataset

    # バージョン 1 とグラフのコピーは説明とレシピ (バージョンの確認と, レシピが外を指
    # さないことの確認)
    if version != GRAPHS_FORMAT_VERSION and not readable_version(version):
        raise ValueError(
            f"format_version {version} のデータセットは、入っている ML-EDA "
            f"(バージョン {DATASET_FORMAT_VERSION} と "
            f"{' と '.join(str(v) for v in ITEMS_FORMAT_VERSIONS)} と "
            f"{MATERIALS_FORMAT_VERSION} と {GRAPHS_FORMAT_VERSION}) では読めま"
            "せん。"
        )
    file = inside(path, str(info.get("recipe", "recipe.yaml")))
    recipe = yaml.safe_load(file.read_text(encoding="utf-8"))
    dataset = Dataset(path=path, info=info, frames={}, recipe=recipe)

    return dataset


def row_inputs(
    spec: dict, data_dir: Path, dataset: Dataset, inputs: Optional[dict]
) -> tuple[Optional[dict], list[str]]:
    """
    1 件の配列の行を選ぶデータセットで, モデルの入力ごとに行と使った
    tokenizer を書き足す関数

    学習済みのモデルの tokenizer で番号にした文と, 注意のマスクも書いた音声
    では, 1 件の配列の 0 行目と 1 行目が別の入力になる (ML-EDA の書き出し
    の決まり). 行と tokenizer は ML-EDA の model_inputs から引き, 手順の
    名前では分けない

    Parameters
    ----------
    spec: dict
        モデルの定義
    data_dir: Path
        ML-EDA で書き出したデータセットのディレクトリ
    dataset: Dataset
        データセット (バージョン 1. レシピを持つ)
    inputs: Optional[dict]
        渡されたモデルの入力ごとの出どころ

    Returns
    ----------
    inputs: Optional[dict]
        行と tokenizer を書き足した入力ごとの出どころ (行を選ぶ入力が
        無ければ渡したまま)
    notes: list[str]
        推論に必要なものの注意書き (学習済みのモデルの前処理でなければ空)

    Raises
    ----------
    ValueError
        モデルの入力の名前が model_inputs のどの入力とも合わず, row も
        書いていない場合
    """
    # 中身の配列に 1 件ごとの前処理をかけたデータセットだけ
    if not (dataset.recipe or {}).get("item_steps"):
        return inputs, []
    found = model_inputs(data_dir)["inputs"]
    notes = source_notes(found)
    rows = {
        item["name"]: item for item in found if item.get("row") is not None
    }
    if not rows:
        return inputs, notes

    # ML-EDA の入力の名前ごとの行と tokenizer (tokenizer は 0 行目だけが
    # 持つ)
    written = dict(inputs or {})
    for name in spec["inputs"]:
        item = dict(written.get(name) or {})
        if item.get("source", "items") != "items":
            continue
        if name not in rows and item.get("row") is None:
            op = dataset.recipe["item_steps"][-1].get("op")
            what = ROW_KIND_NAMES.get(str(dataset.info.get("kind")), "データ")
            raise ValueError(
                f"手順 {op} で書き出した{what}は、1 件が {'、'.join(rows)} "
                f"の {len(rows)} つの入力に分かれます。モデルの入力 {name} "
                f"の名前を {'、'.join(rows)} のどれかにするか、inputs.{name}"
                ".row で行を選んでください。"
            )
        if item.get("row") is None:
            item["row"] = int(rows[name]["row"])
        if rows.get(name, {}).get("tokenizer") is not None:
            item["tokenizer"] = dict(rows[name]["tokenizer"])
        written[name] = item

    return written, notes


def material_plan(
    spec: dict, data_dir: Path, dataset: Dataset, inputs: Optional[dict]
) -> tuple[dict, list[str]]:
    """
    入力データを 2 つ以上持つデータセットで, モデルの入力ごとの入力データを決める関数

    定義の入力の名前と, ML-EDA の model_inputs の入力の名前で当てる

    Parameters
    ----------
    spec: dict
        モデルの定義
    data_dir: Path
        ML-EDA で書き出したデータセットのディレクトリ
    dataset: Dataset
        データセット
    inputs: Optional[dict]
        渡されたモデルの入力ごとの出どころ (prepend など)

    Returns
    ----------
    inputs: dict
        source, material, row, tokenizer を書き足した入力ごとの出どころ
    notes: list[str]
        推論に必要なものの注意書き

    Raises
    ----------
    ValueError
        定義の入力の名前がデータセットの入力の名前と合わない場合
    """
    # データから受け取る入力 (手順の中身と時刻を除く) の名前をそろえる
    found = {item["name"]: item for item in model_inputs(data_dir)["inputs"]}
    written = dict(inputs or {})
    asked = [name for name in spec["inputs"]
             if (written.get(name) or {}).get("source") not in NOISE_SOURCES]
    if set(asked) != set(found):
        raise ValueError(
            f"モデルの入力 {'、'.join(asked)} の名前を、データセットの入力データの"
            f"入力 {'、'.join(found)} とそろえてください。"
        )

    # 表の列は features, 他は items から読み, 足した入力データは名前を書く
    kinds = {item["name"]: item["kind"] for item in dataset.info["materials"]}
    main = dataset.info["materials"][0]["name"]
    for name in asked:
        item = dict(written.get(name) or {})
        material = found[name]["material"]
        item["source"] = (
            "features" if kinds[material] in ("table", "timeseries")
            else "items"
        )
        if item["source"] == "items" and material != main:
            item["material"] = material
        for key in ("row", "tokenizer"):
            if found[name].get(key) is not None:
                item[key] = found[name][key]
        written[name] = item

    return written, source_notes(list(found.values()))


def source_notes(found: list) -> list[str]:
    """
    学習済みのモデルの前処理で書き出したデータセットで, 推論に必要なものの
    注意書きを返す関数

    Parameters
    ----------
    found: list
        ML-EDA の model_inputs の inputs

    Returns
    ----------
    notes: list[str]
        tokenizer, feature extractor, image processor を使った入力ごとの
        注意書き (無ければ空)
    """
    # 推論でも同じ前処理器を読むための注意書き
    notes = []
    for item in found:
        for key, what in SOURCE_NOTES.items():
            used = item.get(key)
            if not isinstance(used, dict):
                continue
            subject, verb, file = what
            if is_local(used.get("model")):
                notes.append(
                    f"{subject} (手元のディレクトリ {used.get('model')}) で"
                    f"{verb}。推論には transformers と、推論する環境の同じ"
                    "場所にあるこのディレクトリが要ります。"
                )
                continue
            notes.append(
                f"{subject} ({used.get('model')}、revision "
                f"{used.get('revision') or '既定のブランチ'}) で{verb}。推論には "
                f"transformers と、この {file} のファイル (手元のキャッシュか"
                "ネットワーク) が要ります。"
            )

    return notes


def run_summary(run_dir: Path) -> dict:
    """
    ML-Found の実験のディレクトリから, 記録に残す状態を取り出す関数

    Parameters
    ----------
    run_dir: Path
        実験のディレクトリ

    Returns
    ----------
    summary: dict
        場所, 状態, 監視した指標とベストの値とエポック (無いものは None)
    """
    # run.json が無い (古い実験など) 場合は場所だけ
    summary: dict = {"path": str(run_dir.resolve())}
    file = run_dir / "run.json"
    if file.is_file():
        state = json.loads(file.read_text(encoding="utf-8"))
        for key in ("format_version", "status", "monitor", "best_value",
                    "best_epoch", "final_weights", "finished_at"):
            summary[key] = state.get(key)

    return summary


def bundle_notes(
    dataset: Union[Dataset, ItemDataset], run: Optional[dict]
) -> list[str]:
    """
    推論パッケージを作るときの注意 (戻せない変換, 学習を終えていない実験) を返す関数

    Parameters
    ----------
    dataset: Union[Dataset, ItemDataset]
        データセット
    run: Optional[dict]
        実験の状態 (run_summary の結果. 重みのファイルを渡した場合は None)

    Returns
    ----------
    notes: list[str]
        注意の文
    """
    # 実験の状態 (知らないバージョンは読める項目だけを使ったことも)
    notes = []
    if run is not None:
        version = run.get("format_version")
        if isinstance(version, int) and version > RUN_FORMAT_VERSION:
            notes.append(
                f"実験の run.json は新しいバージョン ({version}) です。読める項目だけを"
                "記録しました。"
            )
        if run.get("status") not in (None, "completed"):
            notes.append(
                f"実験の状態は {run.get('status')} です (学習を終えていない"
                "重みの可能性があります)。"
            )
        if run.get("final_weights") == "partial":
            notes.append("重みは途中で止めたエポックのものです。")

    # 外れ値の切り詰めは戻せない (レシピはバージョン 1 のデータセットだけ)
    target = dataset.info.get("target")
    names = dataset.info.get("targets") or ([target] if target else [])
    recipe = dataset.recipe if isinstance(dataset, Dataset) else {}
    clipped = [
        name for name in names
        if any(spec["op"] == "clip" for spec, _ in target_steps(recipe, name))
    ]
    if clipped:
        notes.append(
            f"目的変数の列 {'、'.join(clipped)} を外れ値で切り詰めているので、"
            "予測は切り詰めた範囲の値になります。"
        )

    # 分類のクラスの名前は, 前処理の後の値のまま答える
    if dataset.info.get("task") != "classification":
        notes.extend(unit_notes(recipe, names))

    return notes


def make_bundle(
    path: Union[str, Path], spec: Union[str, Path, dict],
    dataset: Union[str, Path, None], weights: Union[str, Path],
    inputs: Optional[dict] = None, output: Optional[str] = None,
    kind: Optional[str] = None,
    target_scale: Union[dict, str, None] = None,
    conclusion: Optional[dict] = None, decision: Optional[dict] = None,
    name: Optional[str] = None, copy_weights: bool = True,
    overwrite: bool = False, role: Optional[str] = None,
    form: Optional[str] = None, output_options: Optional[dict] = None,
    target: Optional[dict] = None, procedure: Optional[dict] = None,
    pretrained: Optional[dict] = None, items: Optional[dict] = None,
    calibrate: Optional[str] = None, seed: Optional[int] = None,
    sound: Optional[dict] = None, rates: Optional[dict] = None
) -> dict:
    """
    推論の推論パッケージを作り, 見本を推論できることを確かめる関数

    Parameters
    ----------
    path: Union[str, Path]
        作るディレクトリ
    spec: Union[str, Path, dict]
        モデルの定義 (ML-ModelControl の形) かそのファイル. 式でつないだ
        モデルの定義 (バージョン 4) では, 入力と出力の形を定義から決めるので,
        name, copy_weights, overwrite, role, pretrained, seed, sound, rates
        だけを渡せる
    dataset: Union[str, Path, None]
        ML-EDA で書き出したデータセットのディレクトリ (バージョン 1 か, 入力データを
        2 つ以上持つバージョン 4 か, バージョン 2 のファイルの組か, 式で使う
        バージョン 5 のグラフ). None は雑音だけの推論パッケージ (データセットを持たず, 件数
        と種で推論する. バージョン 5. 表の出力はバージョン 7) か, 座標だけか乱数
        だけから計算する式 (画像などを作る式は, 学習に使ったデータセットを渡す
        と, 答えを画像として書く)
    weights: Union[str, Path]
        重み (state_dict) のファイルか, ML-Found の実験のディレクトリ
        (final_model.pt を使い, 実験の状態を記録する. 式でつないだモデルでは
        formulas/ の重みを使う)
    inputs: Optional[dict] = None
        モデルの入力ごとの source と prepend (入力が 1 つなら省略可).
        source は features, items, state, time のどれかで, state と time
        は繰り返しの手順の中身と時刻. 入力データを 2 つ以上持つデータセットでは,
        定義の入力の名前を入力データの名前 (ML-EDA の model_inputs の名前) に
        そろえる. source と, 足した入力データの中身を受ける入力の material (入力データの
        名前) は名前から決めて書く
    output: Optional[str] = None
        出力が辞書のモデルで使う出力の名前
    kind: Optional[str] = None
        出力の扱い方 (logits, probabilities, value. 省略するとタスクから)
    target_scale: Union[dict, str, None] = None
        学習のスクリプトが目的の値を (y - center) / scale にして学習した
        場合の center と scale (出力を元に戻す). "train" は, データセット
        の学習用の分割の目的の値の平均と標準偏差 (よくある決め方).
        数値の配列では, center と scale はチャンネルごとの数の並び
    conclusion: Optional[dict] = None
        結論の決め方の既定値 (項目は conclude の rules)
    decision: Optional[dict] = None
        意思決定の決め方の既定値 (型と項目は decide の decision)
    name: Optional[str] = None
        推論パッケージの名前 (省略するとディレクトリの名前)
    copy_weights: bool = True
        重みを推論パッケージにコピーするか (コピーしない場合は絶対パスで
        指す). コピーする場合も, 再配布できると確かめられなかった学習済み
        の重みはコピーせず, 使うときに出どころから読んで hash で確かめる.
        ただし, 次の重みは確かめられなくても推論パッケージに含める: 定義
        で外部の重み (weights) を重ねたもの, 学習で変わったもの,
        ライセンスかリビジョンを読めなかったもの. 確かめられなかった重み
        は, 含めたものも出どころから読むものも notes に注意を書く
    overwrite: bool = False
        既にある推論パッケージを上書きするか
    role: Optional[str] = None
        役割 (predict, generate, rank, group, effect. 省略すると
        predict. 雑音だけの推論パッケージは generate)
    form: Optional[str] = None
        出力の形 (class, value, distribution, mask, point_cloud, vector,
        text, image, table, position, segments, audio, array. 省略すると
        タスクから. 雑音だけの推論パッケージは要る. table は雑音だけの推論
        パッケージだけ)
    output_options: Optional[dict] = None
        出力の形ごとの欄 (distribution の quantiles, 雑音から始まる手順の
        shape, mask の classes, table の columns (列の符号化の並びか, その
        JSON のファイル. shape は省くと符号化した行の幅), text の blank
        (CTC の空白の番号. 渡すと文に戻す前に縮める), segments の
        classes, step (1 刻みの秒), threshold, min_seconds (省くと 0.5
        と 0.1. 意味は segments_from_logits と同じ), array の
        channel_axis, channels, target_shape (省くとデータセットの正解の
        配列の値. 違う値を渡すと止まる)). データセットの
        レシピで正解の文の手順が CTC の戻し方 (decoding: ctc) なら,
        blank は state.blank と同じ値で必ず書く. CTC の戻し方でなければ
        書かない. どちらかに反すると止まる
    target: Optional[dict] = None
        正解の種類 (kind) と出どころ (origin. ML-EDA のバージョン 2 の
        target.origin の形). 省略すると列の出力は kind: column, 他は null
    procedure: Optional[dict] = None
        繰り返しの手順 (name, steps, seed, options)
    pretrained: Optional[dict] = None
        ノードの名前 (部分モデルの中のノードは <外のノード>.<中のノード>)
        ごとの重みのライセンスの情報 (ML-ModelControl の pretrained_info
        の形). 省略すると pretrained_info で読む
    items: Optional[dict] = None
        バージョン 2 のデータセットの 1 件の扱い (input, target, prepare,
        options, values, restore. 省いた欄はデータセットから. 点を選ぶ
        扱い方は options.points が要る)
    calibrate: Optional[str] = None
        分類の確率の補正の選び方 (platt か isotonic. 検証用の分割で当て
        はめる). 補正すると, 予測と意思決定は補正した確率を使う. 省くと
        補正しない
    seed: Optional[int] = None
        式の中の乱数の種 (乱数を引く式だけ. 省くと 0)
    sound: Optional[dict] = None
        式の値を音として書く決まり (式だけ. rate (サンプリング周波数), axis
        (1 件の値の形のうち, サンプルの並ぶ軸), apart (チャンネルを左右の音で
        なく別々の音とみなすか)). 渡すと, 答えを WAV に書く. ML-Found の実験の
        値の一覧にある
    rates: Optional[dict] = None
        式の入力の名前から, 学習に使った音のサンプリング周波数 (式だけ). 違う
        周波数の音は, 理由を付けて飛ばす

    Returns
    ----------
    info: dict
        書き出した inference.yaml の中身. check は, 検証用の分割を推論
        した評価 (accuracy, MAE, IoU, Chamfer 距離のどれか) を実験の記録
        と比べた結果. 記録と比べられないときは, recorded と matches が
        None になる. 目的の列が無いとき, 推論に失敗したとき, 雑音だけの
        推論パッケージのときなどは, check が None になる. matches が
        False のときは notes に注意を足す. そのときは, 学習のスクリプト
        が前処理の外でしたこと (目的の値の標準化など) を書き忘れたか,
        指標の計算方法が違うことを疑う

    Raises
    ----------
    FileExistsError
        ディレクトリが既にあり, overwrite が False の場合と, 推論パッケージではない
        ディレクトリを上書きしようとした場合
    ValueError
        定義, 重み, 入力と出力のつなぎ方が合わない場合
    """
    # 置き換えられるのは, 前に作った推論パッケージだけ
    final = Path(path).expanduser().resolve()
    if final.exists():
        if not overwrite:
            raise FileExistsError(f"{final} は既にあります。")
        if not (final / "inference.yaml").is_file():
            raise FileExistsError(f"{final} は推論パッケージではないので上書きしません。")

    # 確率の補正の選び方
    if calibrate is not None and calibrate not in CALIBRATE_METHODS:
        raise ValueError(
            f"calibrate は {'、'.join(CALIBRATE_METHODS)} のどれかにして"
            f"ください (今は {calibrate})。"
        )

    # モデルの定義 (式の定義では, 決まりが定義にある設定を断る)
    if isinstance(spec, (str, Path)) and not Path(spec).expanduser().is_file():
        raise ValueError(f"モデルの定義 {spec} はファイルではありません。")
    spec_dict = load_spec(spec)
    formula = is_formula(spec_dict)
    if formula:
        refuse_options({
            "inputs": inputs, "output": output, "kind": kind,
            "target_scale": target_scale, "conclusion": conclusion,
            "decision": decision, "form": form,
            "output_options": output_options, "target": target,
            "procedure": procedure, "items": items, "calibrate": calibrate
        })
    elif seed is not None or sound or rates:
        raise ValueError(
            "乱数の種 (seed) と、音の書き方と周波数 (sound、rates) は、式で"
            "つないだモデルだけに渡せます。"
        )

    # 重みの場所と, 実験のディレクトリなら記録する状態
    source: Optional[Path] = Path(weights).expanduser().resolve()
    run = None
    if source.is_dir():
        run = run_summary(source)
        source = run_weights(source) if formula else source / "final_model.pt"
    if source is not None and not source.is_file():
        raise ValueError(f"重み {source} がありません。")
    check_units(spec_dict)
    item_info = None
    data_dir = None
    token_notes: list[str] = []
    points = formula and is_points(spec_dict)
    takes = formula and is_takes(spec_dict)
    tabled = formula and is_tabled(spec_dict)
    if takes and dataset is not None and told_columns(spec_dict):
        # 番号に直して学習した種類の列は, 名前でも渡せるようにする
        spec_dict = with_kinds(spec_dict, read_dataset(
            Path(dataset).expanduser().resolve(), frames=False
        ).recipe)
    if points or takes:
        # 学習にデータを使っていても, この式に渡すのは座標か測ったデータだけ
        dataset = None
    elif dataset is None and formula and not is_draws(spec_dict):
        raise ValueError(
            "式でつないだモデルの推論パッケージには、学習に使ったデータセット"
            "が必要です。座標や測ったデータだけから計算する式と、データを受け"
            "取らない式では要りません。"
        )
    if dataset is None:
        # 雑音だけの推論パッケージと, 座標か乱数か測ったデータの式の推論パッケー
        # ジ (データセットを持たず, 説明とレシピが空)
        full: Union[Dataset, ItemDataset] = Dataset(
            path=final, info={}, frames={}, recipe={}
        )
        if not formula:
            kinds, inputs = noise_fields(
                spec_dict, inputs, role, form, output_options, target,
                procedure, target_scale, items
            )
    else:
        data_dir = Path(dataset).expanduser().resolve()
        if not data_dir.is_dir():
            raise ValueError(
                f"データセット {data_dir} はディレクトリではありません。"
            )
        full = read_dataset(data_dir, frames=True)
        if full.info.get("kind") == "graph" and not tabled and not (
            formula and is_draws(spec_dict)
        ):
            raise ValueError(
                "このデータセットは、大きさの違うグラフの 1 枚を 1 件とします。"
                "推論パッケージを作れるのは、頂点や辺の値を渡す式でつないだモデ"
                "ルだけです。"
            )
    if formula:
        if isinstance(full, ItemDataset):
            raise ValueError(
                "式でつないだモデルの推論パッケージは、ファイルの組のデータ"
                "セットからは、まだ作れません。"
            )
        kinds, inputs = formula_fields(spec_dict, full)
        kinds["role"] = role or kinds["role"]
        kinds["output"], inputs = add_sounds(
            kinds["output"], inputs, value_item(spec_dict), sound, rates
        )
    elif isinstance(full, ItemDataset):
        if target_scale is not None:
            raise ValueError("バージョン 2 のデータセットの推論パッケージに target_scale は"
                             "使えません。")
        kinds, item_info = item_fields(
            full, role, form, output_options, target, items
        )
        check_point_count(spec_dict, inputs, item_info)
    elif data_dir is not None:
        if items is not None:
            raise ValueError("items はバージョン 2 のデータセットの推論パッケージだけに使え"
                             "ます。")
        if isinstance(target_scale, str):
            target_scale = train_scale(full, target_scale)
        inputs, token_notes = (
            material_plan if full.info.get("materials") else row_inputs
        )(spec_dict, data_dir, full, inputs)
        # 前処理と重みのモデルの比べ (違えば保存の前に止め, リビジョンを確かめ
        # られなければ注意に残す)
        unchecked = compare_sources(spec_dict, full.recipe or {})
        for message in unchecked:
            warnings.warn(message)
        token_notes += unchecked
        if form == "array":
            output_options = array_output(full.info, plain(output_options))
        kinds = output_fields(
            str(full.info.get("task", "")), role, form, output_options,
            target
        )
        check_ctc_blank(full.recipe or {}, kinds["output"].get("blank"))

    # 学習済みの重みを読むノードの置き方 (無ければ丸ごとのコピー)
    spec_dict, records, kept, weight_notes, external = plan_weights(
        spec_dict, source, pretrained, copy_weights
    )

    # 隣の一時ディレクトリに作り, 確かめてから入れ替える
    writing = final.with_name(f".{final.name}.writing")
    if writing.exists():
        shutil.rmtree(writing)
    writing.mkdir(parents=True)
    try:
        dump_spec(spec_dict, writing / "model_spec.yaml")
        if data_dir is not None:
            (writing / "dataset").mkdir()
            shutil.copy(data_dir / "dataset.yaml", writing / "dataset")
        if data_dir is not None and item_info is None:
            recipe_name = str(full.info.get("recipe", "recipe.yaml"))
            if Path(recipe_name).name != recipe_name:
                raise ValueError(f"レシピの名前 {recipe_name} がファイルの"
                                 "名前ではありません。")
            shutil.copy(data_dir / recipe_name,
                        writing / "dataset" / recipe_name)
            # 学習に使った件の指紋 (推論で学習に使った件を示すため).
            # 画像などは前処理の後の件で, 列を予測する表と時系列は元の行で
            # 比べる. 表が先頭で写真を足したものは, 写真の場所の文字で比べない
            # ように, 学習に使う列と写真の配列の組で比べる
            written = write_learned(full, writing / "dataset")
            if not written and full.info.get("kind") in (
                "table", "timeseries"
            ) and kinds["output"].get("form") != "table":
                copy_table_learned(data_dir, writing / "dataset")
        elif data_dir is not None and isinstance(full, ItemDataset):
            # バージョン 2 のデータセットは, 入力の元のファイルの中身で比べる
            write_item_learned(full, writing / "dataset")
        # 実験が残した, 渡すデータの見本
        sample = run_sample(spec) if takes else None
        if sample is not None:
            shutil.copy(sample, writing / SAMPLE_FILE)
        # 重みの要らない式は, 写さないときも空の重みを置く
        copy_weights = copy_weights or source is None
        if copy_weights and kept is not None:
            torch.save(kept, writing / "final_model.pt")
        elif copy_weights:
            shutil.copy(source, writing / "final_model.pt")
        hub_notes = copy_hub_settings(spec_dict, source, writing)
        info = {
            "format_version": formula_version(spec_dict, FORMULA_VERSIONS)
            if formula else COMPLEX_BUNDLE_VERSION
            if any(complex_sides(full.info)) else MATERIAL_BUNDLE_VERSION
            if full.info.get("materials") else bundle_version(
                data_dir, item_info, kinds["output"]["form"], inputs,
                kinds["output"].get("blank") is not None
            ),
            "name": name or final.name,
            "created_at": dt.datetime.now().astimezone().isoformat(),
            **kinds,
            "procedure": plain(procedure) if procedure else None,
            "model": {
                "spec": "model_spec.yaml",
                "weights": "final_model.pt" if copy_weights else str(source),
                "output": output,
                "kind": kind,
                "target_scale": target_scale,
                "pretrained": records,
                "external": external,
            },
            "inputs": inputs or {},
            "dataset": None if data_dir is None else "dataset",
            "run": run,
            "conclusion": plain(conclusion or {}),
            "decision": plain(decision) if decision else None,
            "notes": bundle_notes(
                # 式の答えには, 目的変数の前処理の注意は当たらない
                Dataset(path=final, info={}, frames={}, recipe={})
                if formula else full, run
            ) + weight_notes + token_notes + hub_notes,
        }
        if formula:
            # 見本で確かめるまでは, 全ての件を一度に計算する
            info["model"].update(whole=True, seed=seed)
        if tabled:
            info[TABLES] = tables_of(full.info)
        if item_info is not None:
            info["items"] = item_info
        (writing / "inference.yaml").write_text(
            yaml.safe_dump(info, allow_unicode=True, sort_keys=False),
            encoding="utf-8"
        )
        bundle = load_bundle(writing)
        if bundle.from_beside:
            # 式が使う値だけで比べる (使わないものは, 新しいデータに無いため)
            write_used_learned(writing / "dataset", {
                name: split_sources(bundle, full, name, 0, len(frame))
                for name, frame in full.frames.items()
            })
        if calibrate is not None and not (
            bundle.column_output and bundle.form == "class"
        ):
            raise ValueError(
                "確率の補正 (calibrate) は、バージョン 1 のデータセットの分類の推論パッケージ"
                f"だけに使えます (今は出力の形 {bundle.form})。"
            )
        # 結論と意思決定の決め方は重い推論の前に確かめる (列の出力だけ)
        if conclusion or decision:
            bundle.require_column("結論の決め方と意思決定")
        if conclusion:
            errors = check_rules(conclusion, bundle.task, bundle.classes)
            if errors:
                raise ValueError("結論の決め方のエラー: " + "".join(errors))
        if decision:
            from ml_inference.decision import check_decision

            # 既定値の今のやり方は列の名前だけ (推論パッケージのバージョン 3 の形のまま.
            # 決まりはたどり直しで渡す)
            errors = check_decision(decision, bundle)
            if isinstance(decision.get("current"), dict):
                errors.append(
                    "推論パッケージの既定値の current は列の名前にしてください "
                    "(決まりで書いた今のやり方は、バックテストで渡す)。"
                )
            if errors:
                raise ValueError(
                    "意思決定の決め方のエラー: " + "".join(errors)
                )
        if isinstance(full, Dataset) and full.frames:
            # 渡したデータが学習の値の範囲の外かを伝えるため
            write_ranges(bundle, full, writing / "dataset")
        if formula:
            settled = formula_seed(bundle, seed)
            bundle.info["model"]["seed"] = info["model"]["seed"] = settled
        if bundle.from_items:
            check_item_sample(bundle, full)
            measure_items(bundle, full, run, info)
        elif bundle.from_noise:
            check_noise_sample(bundle)
            info["check"] = None
            info["uncertainty"] = None
        elif points:
            sample_inference(bundle, sample_points(spec_dict, SAMPLE_ROWS))
            bundle.info["inputs"] = info["inputs"] = settle_places(bundle)
            info["check"] = None
            info["uncertainty"] = None
        elif tabled:
            made = sample_tables(bundle, full, SAMPLE_ROWS)
            sample_inference(bundle, made)
            info["check"] = None
            info["uncertainty"] = None
        elif takes:
            made, known = sample_takes(bundle)
            if known:
                sample_inference(bundle, [part[:SAMPLE_ROWS] for part in made])
            info["check"] = None
            info["uncertainty"] = None
        elif bundle.column_output:
            check_sample(bundle, full)
            measure_column(bundle, full, run, info, calibrate)
        else:
            check_sample(bundle, full)
            info["check"] = None
            info["uncertainty"] = None
        if formula:
            # 見本で, 1 件ずつの答えが一度に計算した答えと同じなら小分けに
            samples = [] if bundle.from_draws else made if (
                takes or tabled
            ) else (
                sample_points(spec_dict, CHECKED_ITEMS) if points
                else sample_tensors(bundle, full)
            )
            mixes = mixes_tables if tabled else mixes_made if (
                takes and not known
            ) else mixes_items
            whole = mixes(bundle, samples)
            info["model"]["whole"] = whole
            # 件数に依らない乱数を引く式は, 引いた値を使い回せば小分けにできる
            if whole and settled is not None and not bundle.from_draws and (
                not mixes(bundle, samples, shared=True)
            ):
                info["model"]["shared_draws"], whole = True, False
            if bundle.from_columns and not whole:
                # 番号が選べる範囲に無い行は, 計算する前に外す
                values = column_split(
                    bundle, full.frames[train_split(full)]
                )
                numbers = number_checks(
                    bundle, column_tensors(bundle, values)
                ) if values else []
                info["model"].update({"numbers": numbers} if numbers else {})
            info["notes"] += [whole_note(spec_dict)] if whole else []
        (writing / "inference.yaml").write_text(
            yaml.safe_dump(info, allow_unicode=True, sort_keys=False),
            encoding="utf-8"
        )
    except Exception:
        shutil.rmtree(writing, ignore_errors=True)
        raise
    if final.exists():
        shutil.rmtree(final)
    writing.rename(final)

    return info


def plan_weights(
    spec: dict, source: Optional[Path], pretrained: Optional[dict],
    copy_weights: bool
) -> tuple[dict, list, Optional[dict], list[str], list]:
    """
    学習済みの重みを読むノードの置き方と, 推論パッケージに写す重みを決める関数

    Parameters
    ----------
    spec: dict
        モデルの定義
    source: Optional[Path]
        重みのファイル (重みの要らない式なら None)
    pretrained: Optional[dict]
        ノードの名前ごとの重みのライセンスの情報 (省略すると
        pretrained_info で読む)
    copy_weights: bool
        重みを推論パッケージに写すか

    Returns
    ----------
    plan: tuple[dict, list, Optional[dict], list[str], list]
        リビジョンを固定した定義, model.pretrained の記録, 推論パッケージに写す重み (丸ごと
        写すなら None), 注意の文, model.external の記録 (ノードの weights で
        重ねた外部の重みについて)
    """
    # 学習済みの重みを読むノードの置き方 (無ければ丸ごとのコピー)
    # 式の重みのファイルは, ほかの式のモデルの重みも入っているので, 使うものだけ
    infos, notes = lookup_pretrained(spec, pretrained)
    records: list = []
    kept = None
    if infos or is_formula(spec):
        spec = pin_spec(spec, infos)
        state = {} if source is None else torch.load(
            source, map_location="cpu", weights_only=True
        )
        fresh = build_model(spec, seed=0, load_weights=False).state_dict()
        if is_formula(spec):
            state = used_state(state, fresh)
        records, kept, placed = place_weights(
            infos, state, fresh, copy_weights, spec
        )
        notes.extend(placed)

    # ライセンスを確かめずに推論パッケージに写す重みの注意 (写す場合だけ. 置き方の
    # 注意でライセンスを確かめるよう書いたノードは除く)
    if copy_weights:
        noted = {
            str(r["node"]) for r in records if not r["redistributable"]
        }
        looked = None if pretrained is None else {
            str(node) for node in pretrained
        }
        notes.extend(unchecked_notes(spec, noted, looked))

    # 重ねた外部の重みのライセンス (情報を渡した場合はネットワークを使わずに
    # 作成)
    external = external_records(spec, pretrained is None)
    plan = (spec, records, kept, notes, external)

    return plan


def make_ready_bundle(
    path: Union[str, Path], model: str, weights: str,
    library: str = "torchvision", sha256: Optional[str] = None,
    name: Optional[str] = None, license: Optional[dict] = None,
    conclusion: Optional[dict] = None, overwrite: bool = False,
    form: str = "class"
) -> dict:
    """
    学習しない学習済みのモデルの推論パッケージを, 重みのバージョンと hash を固定して作る関数

    重みは推論パッケージに写さず, 使うときに出どころ (ライブラリ) から読む (ユーザー
    が置いたファイルか, 初回に取りに行ったもの). ネットワークを使えない
    場合は, 重みのファイルを PyTorch の保存場所 (torch.hub.get_dir() の
    checkpoints) に置く. 置いたファイルは hash を確かめる前に読み込まれる
    ので, 信頼できるものだけを置く

    Parameters
    ----------
    path: Union[str, Path]
        作るディレクトリ
    model: str
        モデルの名前 (resnet18 など)
    weights: str
        重みの名前 (IMAGENET1K_V1 など. DEFAULT はその時の名前に直す)
    library: str = "torchvision"
        出どころのライブラリ (READY_LIBRARIES の名前)
    sha256: Optional[str] = None
        決めておいた重みの hash (渡すと, 読んだ重みと違えば作らない)
    name: Optional[str] = None
        推論パッケージの名前 (省略するとディレクトリの名前)
    license: Optional[dict] = None
        重みのライセンスの情報 (ML-ModelControl の pretrained_info の
        形). 省略すると pretrained_info で読む
    conclusion: Optional[dict] = None
        結論の決め方の既定値 (種類の予測の推論パッケージだけ)
    overwrite: bool = False
        既にある推論パッケージを上書きするか
    form: str = "class"
        出力の形 (class は種類の予測, vector は分類の最後の層の手前の
        出力の埋め込み)

    Returns
    ----------
    info: dict
        書き出した inference.yaml の中身

    Raises
    ----------
    FileExistsError
        ディレクトリが既にあり, overwrite が False の場合と, 推論パッケージではない
        ディレクトリを上書きしようとした場合
    ValueError
        出どころ, モデル, 重みの名前, 出力の形が無い場合と, 重みを読めない
        場合, hash が sha256 と違う場合, 埋め込みを取り出せない場合
    """
    # 置き換えられるのは, 前に作った推論パッケージだけ
    final = Path(path).expanduser().resolve()
    if final.exists():
        if not overwrite:
            raise FileExistsError(f"{final} は既にあります。")
        if not (final / "inference.yaml").is_file():
            raise FileExistsError(f"{final} は推論パッケージではないので上書きしません。")
    if library not in READY_LIBRARIES:
        raise ValueError(
            f"学習済みのモデルの出どころ {library} はありません (出どころ: "
            f"{'、'.join(READY_LIBRARIES)})。"
        )
    if form not in READY_FORMS:
        raise ValueError(
            f"学習済みのモデルの推論パッケージの出力の形 {form} はありません (形: "
            f"{'、'.join(READY_FORMS)})。"
        )
    if form == "vector" and conclusion:
        raise ValueError(
            "学習済みのモデルの埋め込みの推論パッケージは結論の決め方を持てません。"
        )

    # 重みの説明 (種類の名前の表と前処理) と, 1 つのノードの定義
    found = READY_LIBRARIES[library](model, weights)
    crop = int(found["preprocess"]["crop"])
    spec = ready_spec(found, model)

    # 出どころの重みを読んで hash を求める (初回は取りに行く)
    record, ready, notes, built = ready_record(
        spec, found, library, model, license
    )
    if sha256 is not None and sha256 != record["sha256"]:
        raise ValueError(
            f"{library} の {model} の重み {record['pinned_revision']} の "
            f"hash が決めておいたものと違います (決めたもの "
            f"{sha256[:12]}…、読んだもの {record['sha256'][:12]}…)。"
        )

    # 隣の一時ディレクトリに作り, 確かめてから入れ替える (重みは空)
    writing = final.with_name(f".{final.name}.writing")
    if writing.exists():
        shutil.rmtree(writing)
    writing.mkdir(parents=True)
    try:
        dump_spec(spec, writing / "model_spec.yaml")
        torch.save({}, writing / "final_model.pt")
        info = {
            "format_version": READY_BUNDLE_VERSION,
            "name": name or final.name,
            "created_at": dt.datetime.now().astimezone().isoformat(),
            "role": "predict",
            "output": ready_output(form, found, built, crop),
            "target": None,
            "procedure": None,
            "model": {
                "spec": "model_spec.yaml",
                "weights": "final_model.pt",
                "output": None,
                "kind": "logits" if form == "class" else "value",
                "target_scale": None,
                "pretrained": [record],
            },
            "inputs": {},
            "dataset": None,
            "run": None,
            "conclusion": plain(conclusion or {}),
            "decision": None,
            "check": None,
            "uncertainty": None,
            "notes": notes,
            "ready": ready,
        }
        (writing / "inference.yaml").write_text(
            yaml.safe_dump(info, allow_unicode=True, sort_keys=False),
            encoding="utf-8"
        )
        bundle = load_bundle(writing)
        if conclusion:
            errors = check_rules(conclusion, bundle.task, bundle.classes)
            if errors:
                raise ValueError("結論の決め方のエラー: " + "".join(errors))
        check_ready_sample(bundle)
    except Exception:
        shutil.rmtree(writing, ignore_errors=True)
        raise
    if final.exists():
        shutil.rmtree(final)
    writing.rename(final)

    return info


def ready_spec(found: dict, model: str) -> dict:
    """
    学習済みのモデルの 1 つのノード (model) の定義を作る関数

    Parameters
    ----------
    found: dict
        出どころの重みの説明 (READY_LIBRARIES の関数の結果)
    model: str
        モデルの名前

    Returns
    ----------
    spec: dict
        前処理の後の画像を入力にし, 出どころの部品の出力を logits にする
        定義

    Raises
    ----------
    ValueError
        部品が登録されていない場合と, 定義がエラーの場合
    """
    # 入力は前処理の後の (3, crop, crop) の画像
    crop = int(found["preprocess"]["crop"])
    spec = {
        "format_version": 1,
        "name": model,
        "inputs": {"image": {"shape": [1, 3, crop, crop]}},
        "nodes": {
            "model": {
                "unit": found["unit"], "params": dict(found["params"]),
                "inputs": "image",
            }
        },
        "outputs": {"logits": "model"},
    }
    spec = load_spec(spec)
    check_units(spec)

    return spec


def ready_output(form: str, found: dict, built: Any, crop: int) -> dict:
    """
    学習済みのモデルの推論パッケージの output を作る関数

    Parameters
    ----------
    form: str
        出力の形 (class か vector)
    found: dict
        出どころの重みの説明 (READY_LIBRARIES の関数の結果)
    built: Any
        出どころの重みを読んで組み立てたモデル
    crop: int
        前処理の後の画像の辺

    Returns
    ----------
    output: dict
        種類の予測は種類の名前の表, 埋め込みは 1 件の形 ([幅])

    Raises
    ----------
    ValueError
        埋め込みを取り出せない場合
    """
    # 埋め込みの幅は, 最後の層の入力を確かめた幅 (確かめた後に hook は
    # 外す)
    if form == "class":
        output = {"form": "class", "classes": list(found["classes"])}
        return output
    embedder = ReadyEmbedding(built.eval())
    try:
        width = check_head(embedder, crop)
    finally:
        embedder.release()
    output = {"form": "vector", "shape": [width]}

    return output


def ready_record(
    spec: dict, found: dict, library: str, model: str,
    license: Optional[dict]
) -> tuple[dict, dict, list[str]]:
    """
    学習済みのモデルの重みを出どころから読み, 置き方の記録と ready を作る関数

    Parameters
    ----------
    spec: dict
        1 つのノード (model) の定義
    found: dict
        出どころの重みの説明 (READY_LIBRARIES の関数の結果)
    library: str
        出どころのライブラリ
    model: str
        モデルの名前
    license: Optional[dict]
        重みのライセンスの情報 (省略すると pretrained_info で読む)

    Returns
    ----------
    result: tuple[dict, dict, list[str], Any]
        model.pretrained の記録, ready, 注意の文, 組み立てたモデル

    Raises
    ----------
    ValueError
        出どころの重みを読めない場合
    """
    # 組み立てると部品が出どころの重みを読む (外部の重みのファイルは無い)
    version = str(found["params"].get("weights") or "")
    try:
        built = build_model(spec, seed=0, load_weights=False)
        state = built.state_dict()
    except Exception as error:
        raise ValueError(
            f"{library} の {model} の重み {version} を読めません "
            f"({type(error).__name__}: {inner(error)})。初回はネットワークから"
            f"取りに行きます。ネットワークを使えない場合は "
            f"{found.get('file') or '重みのファイル'} を PyTorch の保存場所 "
            "(torch.hub.get_dir() の checkpoints) に置いてください。"
        ) from error
    keys = node_keys(state, "model")
    infos, notes = lookup_pretrained(
        spec, None if license is None else {"model": license}
    )
    info = infos.get("model") or {
        "unit": found["unit"], "status": "unknown", "redistributable": False,
        "source": "読めなかった (ライセンスの情報を読めない)",
        "unknown_reason": "not_read",
    }

    # バージョンは重みの名前 (名前ごとに重みのファイルが決まる). 重みはコピーしない
    record: dict[str, Any] = {"node": "model"}
    record.update({k: info.get(k) for k in INFO_KEYS})
    record["model"] = model
    record["revision"] = version
    record["pinned_revision"] = info.get("pinned_revision") or version
    record["redistributable"] = bool(info.get("redistributable"))
    record["place"] = "source"
    record["sha256"] = state_hash(state, keys)
    record["keys"] = len(keys)
    ready = {
        "library": library,
        "model": model,
        "weights": version,
        "input": found["input"],
        "preprocess": dict(found["preprocess"]),
        "url": found.get("url"),
        "file": found.get("file"),
        "license": ready_license(info),
    }
    ready["license"]["redistributable"] = record["redistributable"]
    notes = list(notes) + [
        f"重みは推論パッケージにコピーせず、使うときに {library} の {model} の "
        f"{version} を出どころから読み、hash "
        f"({record['sha256'][:12]}…) で確認します。"
    ]
    if info.get("status") != "commercial":
        notes.append(
            f"重みのライセンスは {info.get('license') or '分からない'} "
            f"({info.get('status') or 'unknown'}) です。商用で使う前に配布"
            "元で確認してください。"
        )
    if info.get("gated"):
        notes.append("重みは申請制です。使う人ごとに配布元で申請してください。")

    return record, ready, notes, built


def check_ready_sample(bundle: Bundle) -> None:
    """
    学習済みのモデルの推論パッケージで, 前処理の後の大きさの画像を推論できるかを
    確かめる関数

    Parameters
    ----------
    bundle: Bundle
        作っている推論パッケージ

    Returns
    ----------
    None

    Raises
    ----------
    ValueError
        推論できない場合と, 出力が種類の名前の表か埋め込みの幅と合わない
        場合
    """
    # 予測の関数はこのモジュールを読むので, 使うときに読み込む
    from ml_inference.predict import shape_inputs

    # 前処理の後の (3, crop, crop) の 0 の画像を数件 (埋め込みは読んだ
    # 推論パッケージでも最後の層を確かめる)
    crop = int(bundle.info["ready"]["preprocess"]["crop"])
    images = np.zeros((NOISE_SAMPLE_ROWS, 3, crop, crop), dtype=np.float32)
    tensors = shape_inputs(bundle, {"items": images}, NOISE_SAMPLE_ROWS)
    sample_inference(bundle, tensors)
    if bundle.form == "vector":
        check_head(bundle.model(), crop)


def check_ctc_blank(recipe: dict, blank: Any) -> None:
    """
    出力の空白の番号が, データセットのレシピの正解の文の手順の戻し方と
    合うかを確かめる関数

    戻し方を決めるのはレシピの 1 か所だけなので, 推論パッケージがそれと
    食い違ったまま作られないようにする. 足りない値を自動では埋めない

    Parameters
    ----------
    recipe: dict
        データセットのレシピ
    blank: Any
        出力の空白の番号 (output.blank. 無ければ None)

    Returns
    ----------
    None

    Raises
    ----------
    ValueError
        戻し方が ctc なのに空白の番号が無い場合, 空白の番号がレシピの
        state の blank と違う場合, 戻し方が ctc でないのに空白の番号が
        ある場合
    """
    # 正解の文の手順が無ければ照らさない. decoding の無い古い state は
    # 1 語ずつ生成する戻し方
    step = target_tokenizer_step(recipe)
    if step is None:
        return
    state = step["state"]
    decoding = str(state.get("decoding") or "autoregressive")
    if decoding != "ctc":
        if blank is not None:
            raise ValueError(
                "データセットのレシピの正解の文の手順は CTC の戻し方ではない "
                f"(decoding: {decoding}) ので、output_options に空白の番号 "
                "blank は書かないでください。書くと、生成した文を縮めて"
                "壊してしまいます。"
            )
        return
    expected = state.get("blank")
    if blank is None:
        raise ValueError(
            "データセットのレシピの正解の文の手順は CTC の戻し方 "
            "(decoding: ctc) なので、output_options に空白の番号 blank "
            f"({expected}) を書いてください。書かないと、刻みごとの番号を"
            "縮めずに文へ戻してしまいます。"
        )
    if blank != expected:
        raise ValueError(
            f"output_options の空白の番号 blank {blank} が、データセットの"
            f"レシピの正解の文の手順の空白の番号 {expected} と違います。"
            f"blank を {expected} にしてください。"
        )


def bundle_version(
    data_dir: Optional[Path], item_info: Optional[dict], form: str,
    inputs: Optional[dict] = None, blank: bool = False
) -> int:
    """
    書く推論パッケージの形のバージョンを決める関数

    Parameters
    ----------
    data_dir: Optional[Path]
        データセットのディレクトリ (雑音だけの推論パッケージは None)
    item_info: Optional[dict]
        バージョン 2 のデータセットの 1 件の扱い (バージョン 1 のデータセットは None)
    form: str
        出力の形
    inputs: Optional[dict] = None
        モデルの入力ごとの出どころ
    blank: bool = False
        出力に CTC の空白の番号 (output.blank) があるか

    Returns
    ----------
    version: int
        表の出力は 7, 他の雑音だけの推論パッケージは 5, 数値の配列の出力は
        23, 音声の出力は 22, 時間の区間の出力は 21, CTC の空白の番号があれば
        20, 1 件の配列の行を選ぶ入力があれば 19, バージョン 2 のデータセット
        の推論パッケージは 4, 他は 3

    Raises
    ----------
    ValueError
        バージョン 2 のデータセットの推論パッケージに CTC の空白の番号が
        ある場合と, 時間の区間か音声か数値の配列の出力がある場合
    """
    # 読む側が知る古いバージョンで書けるものは古いバージョンで (表の出力の形を持つバージョンは
    # 雑音だけの推論パッケージでなくても 7 にし, 読むときのエラーにする)
    if form == "table":
        version = TABLE_BUNDLE_VERSION
    elif data_dir is None:
        version = NOISE_BUNDLE_VERSION
    elif form == "segments" and item_info is not None:
        raise ValueError(SEGMENTS_ONLY)
    elif form == "segments":
        version = SEGMENTS_BUNDLE_VERSION
    elif form == "audio" and item_info is not None:
        raise ValueError(AUDIO_ONLY)
    elif form == "audio":
        version = AUDIO_BUNDLE_VERSION
    elif form == "array" and item_info is not None:
        raise ValueError(ARRAY_ONLY)
    elif form == "array":
        version = ARRAY_BUNDLE_VERSION
    elif blank and item_info is not None:
        raise ValueError(
            "バージョン 2 のデータセットの推論パッケージには、CTC の空白の番号 "
            "(output_options の blank) は使えません。"
        )
    elif blank:
        version = CTC_BUNDLE_VERSION
    elif any(
        isinstance(item, dict) and item.get("row") is not None
        for item in (inputs or {}).values()
    ):
        version = ROW_BUNDLE_VERSION
    elif item_info is not None:
        version = ITEMS_BUNDLE_VERSION
    else:
        version = COLUMN_BUNDLE_VERSION

    return version


def noise_fields(
    spec: dict, inputs: Optional[dict], role: Optional[str],
    form: Optional[str], options: Optional[dict], target: Optional[dict],
    procedure: Optional[dict], target_scale: Union[dict, str, None],
    items: Optional[dict]
) -> tuple[dict, dict]:
    """
    雑音だけの推論パッケージの役割, 出力の形, 正解の項目と入力を決める関数

    Parameters
    ----------
    spec: dict
        モデルの定義
    inputs: Optional[dict]
        モデルの入力ごとの出どころ (入力が 1 つなら省略可)
    role: Optional[str]
        役割 (省略すると generate)
    form: Optional[str]
        出力の形
    options: Optional[dict]
        出力の形ごとの欄 (shape が要る)
    target: Optional[dict]
        正解の種類と出どころ (使えない. 正解は null)
    procedure: Optional[dict]
        繰り返しの手順
    target_scale: Union[dict, str, None]
        目的の値の標準化 (使えない)
    items: Optional[dict]
        バージョン 2 のデータセットの 1 件の扱い (使えない)

    Returns
    ----------
    fields: dict
        role, output, target
    inputs: dict
        入力ごとの出どころ (省いた 1 つの入力は state)

    Raises
    ----------
    ValueError
        データセットの要る項目を渡した場合と, 手順か出力の形が無い場合
    """
    # データセットの要る項目は使えない
    if target_scale is not None or items is not None or target is not None:
        raise ValueError(
            "ノイズだけの推論パッケージ (データセット無し) に target_scale、items、"
            "target は使えません。"
        )
    if not procedure:
        raise ValueError(
            "ノイズだけの推論パッケージ (データセット無し) にはノイズから始まる手順 "
            "(procedure) が必要です。"
        )
    if form is None:
        raise ValueError(
            "ノイズだけの推論パッケージ (データセット無し) では出力の形 (form) を選んで"
            "ください。"
        )
    if form == "ranking":
        raise ValueError(RANKING_ONLY)
    if form == "cluster":
        raise ValueError(GROUP_ONLY)
    if form == "effect":
        raise ValueError(EFFECT_ONLY)
    if form == "segments":
        raise ValueError(SEGMENTS_ONLY)
    if form == "audio":
        raise ValueError(AUDIO_ONLY)
    if form == "array":
        raise ValueError(ARRAY_ONLY)

    # 出力の形 (役割は省くと生成する. 正解は無し. 表の列の符号化は
    # 推論パッケージにコピーし, 1 件の形は省くと符号化した行の幅)
    if (options or {}).get("blank") is not None:
        raise ValueError(
            "ノイズだけの推論パッケージ (データセット無し) に、CTC の空白の番号 "
            "(output_options の blank) は使えません。"
        )
    output = {"form": form, **plain(dict(options or {}))}
    if "form" in (options or {}):
        raise ValueError("output_options に form は書けません (form で選ぶ)。")
    if form == "table":
        if output.get("columns") is None:
            raise ValueError(
                "表の出力の形 (table) には output_options の columns (列の"
                "エンコードの並びか、その JSON のファイル) が必要です。"
            )
        output["columns"] = plain(read_table_columns(output["columns"]))
        errors = check_table_columns(output["columns"])
        if errors:
            raise ValueError("列のエンコードのエラー: " + "".join(errors))
        output.setdefault("shape", [table_width(output["columns"])])
    fields = {
        "role": role or "generate",
        "output": output,
        "target": None,
    }
    errors = check_kinds(fields)
    if errors:
        raise ValueError("出力の形のエラー: " + "".join(errors))

    # 入力が 1 つで省いたら手順の中身
    plan = dict(inputs or {})
    if not plan and len(spec["inputs"]) == 1:
        plan = {next(iter(spec["inputs"])): {"source": "state"}}

    return fields, plan


def check_noise_sample(bundle: Bundle) -> None:
    """
    雑音だけの推論パッケージの手順で数件を作り, 出力の形を確かめる関数

    Parameters
    ----------
    bundle: Bundle
        作っている推論パッケージ

    Returns
    ----------
    None

    Raises
    ----------
    ValueError
        手順を動かせない場合と, 出力の形が合わない場合
    """
    # 予測の関数はこのモジュールを読むので, 使うときに読み込む
    from ml_inference.predict import shape_inputs

    # 種は手順の種で数件
    tensors = shape_inputs(bundle, {}, NOISE_SAMPLE_ROWS)
    sample_inference(bundle, tensors, NOISE_SAMPLE_ROWS)


def sample_inference(
    bundle: Bundle, tensors: list, count: Optional[int] = None
) -> None:
    """
    見本の入力で推論して読み, 失敗を分かりやすいエラーにする関数

    Parameters
    ----------
    bundle: Bundle
        作っている推論パッケージ
    tensors: list
        モデルの入力の順のテンソル
    count: Optional[int] = None
        件数 (入力の無い式だけで要る)

    Returns
    ----------
    None

    Raises
    ----------
    ValueError
        推論か出力の読み方に失敗した場合
    """
    # 予測の関数はこのモジュールを読むので, 使うときに読み込む
    from ml_inference.predict import decode, run_model

    # 形のエラーは分かりやすい文に (つなぎ方のエラーメッセージはそのまま. 長いエラー
    # の文は始めだけ)
    try:
        outputs = run_model(bundle, tensors, 64, "cpu", count=count)
        decode(bundle, outputs)
    except ValueError:
        raise
    except Exception as error:
        text = inner(error)
        text = text if len(text) <= 300 else text[:300] + " …"
        hint = (
            "重みが定義と合いません。学習に使った定義と重みの組を選んで"
            "ください" if "state_dict" in text else
            "入力のつなぎ方 (inputs) と定義の入力の形を確認してください"
        )
        raise ValueError(
            f"見本の推論に失敗しました ({type(error).__name__}: {text})。"
            f"{hint}。"
        ) from error


def measure_column(
    bundle: Bundle, dataset: Dataset, run: Optional[dict], info: dict,
    calibrate: Optional[str] = None
) -> None:
    """
    列の出力の推論パッケージの, 記録との比べと予測誤差を測る関数

    実験の記録との比べと予測誤差を測って説明に書く

    Parameters
    ----------
    bundle: Bundle
        作っている推論パッケージ
    dataset: Dataset
        分割の表を持つデータセット
    run: Optional[dict]
        実験の状態 (run_summary の結果)
    info: dict
        書き足す inference.yaml の中身 (check, uncertainty, notes.
        補正すれば calibrate)
    calibrate: Optional[str] = None
        確率の補正の選び方 (省くと補正しない)

    Returns
    ----------
    None

    Raises
    ----------
    ValueError
        補正するのに, 検証用の分割と目的の列が無い場合
    """
    # 記録との比べは注意のためなので, 失敗しても作るのは止めない (記録は
    # 補正の前のモデルの指標なので, 補正の前に比べる)
    try:
        info["check"] = check_against_run(bundle, dataset, run)
    except Exception as error:
        info["check"] = None
        info["notes"].append(
            f"検証用の分割を推論して記録と比べられませんでした ({inner(error)})。"
        )
    mark_unit(bundle, info["check"])
    if info["check"] and info["check"]["matches"] is False:
        info["notes"].append(check_note(info["check"]))

    # 確率の補正 (頼まれたものなので, できなければ止める). 予測誤差は補正
    # した確率で測る
    from ml_inference.uncertainty import (
        fit_column_calibration, measure_uncertainty
    )

    if calibrate is not None:
        info["calibrate"] = fit_column_calibration(
            bundle, dataset, calibrate
        )

    # 意思決定のための予測誤差 (失敗しても作るのは止めない. 正解の列が
    # 複数なら意思決定を使えないので測らない)
    if len(bundle.targets) > 1:
        info["uncertainty"] = None
        return
    try:
        info["uncertainty"] = measure_uncertainty(bundle, dataset)
        mark_unit(bundle, info["uncertainty"])
    except Exception as error:
        info["uncertainty"] = None
        info["notes"].append(f"予測誤差を測れませんでした ({inner(error)})。")


def mark_unit(bundle: Bundle, measured: Optional[dict]) -> None:
    """
    測った値に, 予測を元の単位に戻す決まりの番号を付ける関数

    番号は, 前のバージョンと今とで予測の単位が違うデータセットにだけ付ける

    Parameters
    ----------
    bundle: Bundle
        推論パッケージ
    measured: Optional[dict]
        予測誤差か, 実験の記録との比べ (書き換える)

    Returns
    ----------
    None
    """
    if measured and units_changed(bundle):
        measured["unit_rule"] = UNIT_RULE


def units_changed(bundle: Bundle) -> bool:
    """
    前のバージョンと今とで, 予測の単位が違う推論パッケージかを返す関数

    Parameters
    ----------
    bundle: Bundle
        推論パッケージ

    Returns
    ----------
    changed: bool
        単位が違うか (分類は値を戻さないので, いつも違わない)
    """
    changed = bundle.task != "classification" and restoring_changed(
        bundle.dataset.recipe, bundle.targets
    )

    return changed


def drop_old_records(bundle: Bundle) -> None:
    """
    前のバージョンが今と違う単位で測った値を, 使わないようにする関数

    今の単位の予測に, 違う単位の予測誤差を当てると, 幅と量の判断が何も
    言わずに誤るため

    Parameters
    ----------
    bundle: Bundle
        読み込んだ推論パッケージ (info を書き換える. ファイルは変えない)

    Returns
    ----------
    None
    """
    info = bundle.info
    if units_changed(bundle):
        old = [key for key in ("uncertainty", "check")
               if info.get(key) and info[key].get("unit_rule") != UNIT_RULE]
        bundle.cache["old_uncertainty"] = "uncertainty" in old
        info.update(dict.fromkeys(old))
        note = old_unit_note(bundle, old)
    else:
        # 予測の単位は同じでも, 記録との比べは単位をそろえていなかった
        old = ["check"] if compared_across_units(bundle) else []
        note = (
            "この推論パッケージは、元の単位で測った誤差を、前処理の後の単位で残した"
            "実験の記録と比べる古いバージョンで作ったものです。単位が違うので、"
            "この比較は使いません。推論パッケージを作り直すと、単位をそろえて"
            "比べ直します。"
        )
        if old:
            info["check"] = {
                **info["check"], "recorded": None, "matches": None
            }
    if not old:
        return

    # 違う単位の値で書いた「合いません」の注意も外す
    notes = [
        text for text in info.get("notes") or []
        if not ("実験の記録" in text and "合いません" in text)
    ]
    info["notes"] = [*notes, note]


def compared_across_units(bundle: Bundle) -> bool:
    """
    元の単位の誤差が, 前処理の後の単位の実験の記録と合わないとした, 前の
    バージョンの比べかを返す関数

    Parameters
    ----------
    bundle: Bundle
        読み込んだ推論パッケージ

    Returns
    ----------
    across: bool
        違う単位のまま比べたか (今のバージョンは, 元の単位で合わなければ単位を
        そろえた 2 つの値を scaled に残す)
    """
    check = bundle.info.get("check") or {}
    across = (
        bundle.task != "classification" and check.get("metric") == "mae"
        and check.get("matches") is False and "scaled" not in check
        and any(unit_steps(bundle.dataset.recipe, name)
                for name in bundle.targets)
    )

    return across


def old_unit_note(bundle: Bundle, old: list[str]) -> str:
    """
    前のバージョンが違う単位で測った値を使わないことの, 注意の文を返す関数

    Parameters
    ----------
    bundle: Bundle
        推論パッケージ
    old: list[str]
        使わない記録 (uncertainty, check)

    Returns
    ----------
    note: str
        注意の文
    """
    steps = unrestorable_steps(bundle.dataset.recipe, bundle.targets)
    unit = (
        f"「{'」と「'.join(steps)}」の手順をかけた後の値"
        if steps else "元の単位の値"
    )
    names = {"uncertainty": "予測誤差", "check": "実験の記録との比較"}
    note = (
        "この推論パッケージは、予測を今と違う単位で出す古いバージョンで作った"
        f"ものです。今のバージョンの予測は{unit}なので、作ったときに前の単位で"
        f"測った{'と'.join(names[key] for key in old)}は使いません。推論パッケージ"
        "を作り直すと、今の単位で測り直します。結論や意思決定の決め方に前の単位の"
        "値を書いている場合は、今の単位の値に直してください。"
    )

    return note


def output_fields(
    task: str, role: Optional[str], form: Optional[str],
    options: Optional[dict], target: Optional[dict]
) -> dict:
    """
    推論パッケージの役割, 出力の形, 正解の項目を決める関数

    Parameters
    ----------
    task: str
        データセットのタスク
    role: Optional[str]
        役割 (省略すると predict)
    form: Optional[str]
        出力の形 (省略するとタスクから)
    options: Optional[dict]
        出力の形ごとの欄
    target: Optional[dict]
        正解の種類と出どころ

    Returns
    ----------
    fields: dict
        role, output, target

    Raises
    ----------
    ValueError
        タスクから出力の形を決められない場合と, 欄にエラーがある場合
    """
    # 省略した出力の形はタスクから (正解の無いデータセットでは必須)
    if form is None:
        if task not in ("classification", "regression", "forecasting"):
            raise ValueError(
                f"タスクが {task or '無い'} のデータセットでは出力の形 "
                f"(form: {'、'.join(FORMS)}) を選んでください。"
            )
        form = form_of_task(task)
    if form == "table":
        raise ValueError(
            "表の出力の形 (table) はノイズだけの推論パッケージ (データセット無し) だけに"
            "使えます。"
        )
    if form == "ranking":
        raise ValueError(RANKING_ONLY)
    if form == "cluster":
        raise ValueError(GROUP_ONLY)
    if form == "effect":
        raise ValueError(EFFECT_ONLY)
    output = {"form": form, **plain(dict(options or {}))}
    if "form" in (options or {}):
        raise ValueError("output_options に form は書けません (form で選ぶ)。")
    if form == "segments":
        # 時間の区間は省いた境目と除く秒に既定を書く
        output = segment_output(output)

    # 省略した正解は, 列の出力なら列, 他は不明
    if target is None and form in COLUMN_FORMS:
        target = {"kind": "column"}
    fields = {
        "role": role or "predict",
        "output": output,
        "target": plain(dict(target)) if target is not None else None,
    }
    errors = check_kinds(fields)
    if errors:
        raise ValueError("出力の形のエラー: " + "".join(errors))

    return fields


def split_sources(
    bundle: Bundle, dataset: Dataset, split: str, start: int, stop: int
) -> dict:
    """
    前処理を済ませた分割の一部を, 中身の出どころごとの配列にする関数

    Parameters
    ----------
    bundle: Bundle
        推論パッケージ
    dataset: Dataset
        分割の表を持つデータセット
    split: str
        分割の名前
    start: int
        最初の行 (前後の行の値を渡す式では, 前後の行がそろう行だけを数える)
    stop: int
        最後の行の次

    Returns
    ----------
    sources: dict
        features と items の配列 (あるものだけ). 表の列の式と, 前後の行の値を並
        べる入力では, 式の入力ごとの値
    """
    if bundle.from_near:
        sources = near_split(bundle, dataset, split, slice(start, stop))
        return sources
    sources = {}
    if bundle.from_columns:
        values, _ = column_values(
            bundle, dataset.frames[split].iloc[start:stop]
        )
        sources = {column_key(name): value for name, value in values.items()}
        if is_all_columns(bundle.info["inputs"]):
            return sources

    # 中身の配列はファイルから必要な行だけを読む (入力データが 2 つ以上なら, 足した
    # 入力データは入力データの名前で)
    found = dataset.materials(split)
    main, *added = found
    if bundle.kind in ("table", "timeseries") and not bundle.from_beside:
        sources["features"] = np.asarray(found[main][start:stop])
    else:
        items = {item["source"] for item in bundle.input_plan().values()
                 if item.get("material") is None}
        if not bundle.from_beside or "items" in items:
            sources["items"] = np.asarray(found[main][start:stop])
        if dataset.features and not bundle.from_beside:
            sources["features"] = dataset.frames[split][
                dataset.features
            ].to_numpy(dtype=np.float32)[start:stop]
    for name in added:
        if name in bundle.added_materials:
            sources[name] = np.asarray(found[name][start:stop])
    for material, file in taken_files(bundle).items():
        # ファイルで測った値を渡す入力は, 途中の値の形に合わせる
        place = material or "items"
        sources[place] = file.fit_split(sources[place])

    return sources


def column_split(
    bundle: Bundle, frame: pd.DataFrame
) -> dict[str, np.ndarray]:
    """
    前処理を済ませた分割の表から, 式に渡す列の値を取り出す関数

    Parameters
    ----------
    bundle: Bundle
        from_columns の推論パッケージ
    frame: pd.DataFrame
        分割の表 (全ての行)

    Returns
    ----------
    values: dict[str, np.ndarray]
        表の列を受け取る入力の名前から, 件ごとの値 (前後の行の値を渡す式では,
        前後の行がそろう行だけ)
    """
    if not bundle.from_near:
        values, _ = column_values(bundle, frame)
        return values
    values, reasons = column_values(bundle, numbered_split(bundle, frame))
    kept = np.array([not reason for reason in reasons], dtype=bool)
    values = {name: value[kept] for name, value in values.items()}

    return values


def near_split(
    bundle: Bundle, dataset: Dataset, split: str, chosen: slice
) -> dict:
    """
    前処理を済ませた分割の一部を, 前後の行の値を渡す式の入力にする関数

    Parameters
    ----------
    bundle: Bundle
        from_near の推論パッケージ
    dataset: Dataset
        分割の表を持つデータセット
    split: str
        分割の名前
    chosen: slice
        前後の行がそろう行のうち, 取り出す範囲

    Returns
    ----------
    sources: dict
        near_sources の値. 写真などは, 使うときに, その件の分だけを読む
    """
    frame = numbered_split(bundle, dataset.frames[split])
    values, reasons = column_values(bundle, frame)
    kept = np.flatnonzero([not reason for reason in reasons])[chosen]
    found = dataset.materials(split)
    main, *added = found
    whole = {
        "items": found[main],
        **{name: found[name] for name in added
           if name in bundle.added_materials},
        **{column_key(name): value for name, value in values.items()}
    }
    for material, file in taken_files(bundle).items():
        # ファイルで測った値を渡す入力は, 途中の値の形に合わせる
        place = material or "items"
        whole[place] = file.fit_split(np.asarray(whole[place]))
    sources = {
        name: value[kept] if isinstance(value, NearRows) else (
            NearRows(value, kept)
        ) for name, value in near_sources(
            bundle, whole, near_numbers(bundle, frame)
        ).items()
    }

    return sources


def train_scale(dataset: Dataset, how: str) -> dict:
    """
    学習用の分割の目的の値から, 目的の値の標準化に使う平均と標準偏差を求める関数

    複素数の配列は, 位相が変わらないように平均を引かず (center は 0), 標準偏差
    の代わりに大きさの二乗の平均の平方根で割る

    Parameters
    ----------
    dataset: Dataset
        分割の表を持つデータセット
    how: str
        求め方 (今は train だけ. 平均と標準偏差 (不偏))

    Returns
    ----------
    scale: dict
        center と scale (正解の列が複数なら列ごと, 数値の配列ならチャンネル
        ごとの並び)

    Raises
    ----------
    ValueError
        知らない求め方の場合と, 学習用の目的の値が無い場合
    """
    # 学習のスクリプトが使う PyTorch の std と同じ不偏の標準偏差
    if how != "train":
        raise ValueError(f"target_scale の {how} は知りません (train か辞書)。")
    if "train" not in dataset.frames or not dataset.target:
        raise ValueError("学習用の分割の目的の値が無いので求められません。")
    _, y = dataset.tensors("train")
    if y.is_complex():
        # 学習のスクリプトと同じ, チャンネルごとの大きさ. 全て 0 のチャンネルは
        # 割れないので 1
        axes = [axis for axis in range(y.ndim) if axis != 1]
        width = y.abs().double().square().mean(dim=axes).sqrt()
        scale = {"center": [0.0] * len(width),
                 "scale": width.where(width > 0, 1.0).tolist()}
        return scale
    values = y.float()
    if (dataset.info.get("arrays") or {}).get("target"):
        # 数値の配列は (件数, チャンネル, 空間...) のチャンネルごと. 101325 Pa
        # の周りの小さな揺れでも桁が落ちないように float64 で求め, 全て同じ
        # 値のチャンネルは割れないので 1
        axes = [axis for axis in range(y.ndim) if axis != 1]
        fields = y.double()
        width = fields.std(dim=axes)
        scale = {"center": fields.mean(dim=axes).tolist(),
                 "scale": width.where(width > 0, 1.0).tolist()}
        return scale
    if values.ndim == 2:
        # 正解の列が複数なら列ごと
        scale = {"center": values.mean(dim=0).tolist(),
                 "scale": values.std(dim=0).tolist()}
        return scale
    scale = {"center": values.mean().item(), "scale": values.std().item()}

    return scale


def check_sample(bundle: Bundle, dataset: Dataset) -> None:
    """
    データセットの学習用の見本を推論し, 出力の形を確かめる関数

    Parameters
    ----------
    bundle: Bundle
        作っている推論パッケージ
    dataset: Dataset
        分割の表を持つデータセット

    Returns
    ----------
    None

    Raises
    ----------
    ValueError
        モデルに見本を渡せない場合と, 出力の形がタスクに合わない場合
    """
    sample_inference(bundle, sample_tensors(bundle, dataset))


def train_split(dataset: Dataset) -> str:
    """
    見本の値を取る分割の名前を返す関数

    Parameters
    ----------
    dataset: Dataset
        分割の表を持つデータセット

    Returns
    ----------
    split: str
        train (無ければ先頭の分割)
    """
    split = "train" if "train" in dataset.frames else next(
        iter(dataset.frames)
    )

    return split


def sample_tensors(bundle: Bundle, dataset: Dataset) -> list:
    """
    データセットの学習用の見本を, モデルの入力の順のテンソルにする関数

    Parameters
    ----------
    bundle: Bundle
        作っている推論パッケージ
    dataset: Dataset
        分割の表を持つデータセット

    Returns
    ----------
    tensors: list
        最初の数件の入力
    """
    # 予測の関数はこのモジュールを読むので, 使うときに読み込む
    from ml_inference.predict import shape_inputs

    # 前処理を済ませた学習用の最初の数件 (分割の名前は train を優先)
    sources = split_sources(
        bundle, dataset, train_split(dataset), 0, SAMPLE_ROWS
    )
    tensors = shape_inputs(bundle, sources)

    return tensors


def check_against_run(
    bundle: Bundle, dataset: Dataset, run: Optional[dict]
) -> Optional[dict]:
    """
    データセットの分割を推論パッケージで推論した評価を, 実験の記録と比べる関数

    学習のスクリプトが前処理の外でしたこと (並びの先頭の番号, 目的の値の
    標準化など) を推論パッケージに書き忘れると, 形は合っても予測が誤る. 検証用の
    分割の accuracy か MAE が, 実験の記録 (ベストの値) と合うかで見つける

    Parameters
    ----------
    bundle: Bundle
        作っている推論パッケージ
    dataset: Dataset
        分割の表を持つデータセット
    run: Optional[dict]
        実験の状態 (run_summary の結果)

    Returns
    ----------
    check: Optional[dict]
        check_record の結果 (recorded と matches は, 記録と比べられなければ
        None). 目的の値の無いデータセットは None
    """
    # 予測の関数はこのモジュールを読むので, 使うときに読み込む
    from ml_inference.predict import decode, run_model, shape_inputs

    # 検証用の分割 (無ければテスト用, 学習用) と指標
    if not dataset.target or not dataset.frames:
        return None
    split = next(
        (s for s in ("valid", "test", "train") if s in dataset.frames), None
    )
    if split is None:
        return None
    _, y = dataset.arrays(split)
    if y is None or len(y) == 0:
        return None
    metric = "acc" if bundle.task == "classification" else "mae"

    # 監視した指標が同じで, 最終の重みがベストのときだけ記録と比べる.
    # 比べられない場合は, 値を残すだけなので少しの行で済ませる
    comparable = comparable_run(run, split, len(y), metric)
    rows = len(y) if comparable else min(len(y), CHECK_SAMPLE_ROWS)

    # 学習のスクリプトは, 目的変数の単位を変えたデータセットの誤差を, 変えた
    # 後の単位で記録する. 比べるときは, その単位の誤差も求める
    recipe = bundle.dataset.recipe
    scaled = replace(bundle, dataset=replace(
        bundle.dataset, recipe={**recipe, "steps": []}
    )) if metric == "mae" and comparable and any(
        unit_steps(recipe, name) for name in bundle.targets
    ) else None

    # 少しずつ推論して, 正解の数か誤差の合計だけを積み上げる
    total, scaled_total = 0.0, 0.0
    for start in range(0, rows, CHECK_BATCH):
        stop = min(rows, start + CHECK_BATCH)
        sources = split_sources(bundle, dataset, split, start, stop)
        outputs = run_model(
            bundle, shape_inputs(bundle, sources), stop, "cpu"
        )
        if metric == "acc":
            answers = [bundle.classes[int(i)] for i in y[start:stop]]
            total += float(np.sum(
                np.array(decode(bundle, outputs)["prediction"])
                == np.array(answers)
            ))
            continue
        total += summed_error(bundle, outputs, y[start:stop])
        if scaled is not None:
            scaled_total += summed_error(scaled, outputs, y[start:stop])
    check = check_record(
        run, comparable, split, rows, metric, total / rows,
        None if scaled is None else scaled_total / rows
    )

    return check


def summed_error(
    bundle: Bundle, outputs: np.ndarray, answers: np.ndarray
) -> float:
    """
    モデルの出力と正解の, 絶対誤差の合計を求める関数

    Parameters
    ----------
    bundle: Bundle
        推論パッケージ (誤差は, このレシピの手順を戻した単位)
    outputs: np.ndarray
        モデルの出力
    answers: np.ndarray
        データセットの正解

    Returns
    ----------
    total: float
        行の合計 (正解の列が複数なら, 列の平均の誤差. 学習の mae と同じ)
    """
    # 予測の関数はこのモジュールを読むので, 使うときに読み込む
    from ml_inference.predict import decode, inverse_target

    columns, names = decode(bundle, outputs), bundle.targets
    predicted = np.column_stack(
        [columns[f"prediction:{name}"] for name in names]
    ) if len(names) > 1 else columns["prediction"]
    gaps = np.abs(predicted - inverse_target(bundle, np.asarray(answers)))
    total = float(np.sum(gaps)) / max(1, len(names))

    return total


def comparable_run(
    run: Optional[dict], split: str, rows: int, metric: str
) -> bool:
    """
    実験の記録と推論パッケージの評価を比べられるかを返す関数

    Parameters
    ----------
    run: Optional[dict]
        実験の状態 (run_summary の結果)
    split: str
        評価する分割
    rows: int
        分割の行 (件) の数
    metric: str
        推論パッケージの評価の指標 (acc, mae, iou, chamfer)

    Returns
    ----------
    comparable: bool
        監視した指標が同じ分割の同じ指標で, 最終の重みがベストで, 行の数
        が上限までなら True
    """
    # 監視した指標の分割と名前 (<分割>/<名前>)
    monitor = str((run or {}).get("monitor") or "")
    phase, _, name = monitor.partition("/")
    comparable = (
        run is not None and phase == split and rows <= CHECK_ROWS
        and METRIC_NAMES.get(name) == metric
        and run.get("final_weights") == "best"
        and isinstance(run.get("best_value"), (int, float))
    )

    return comparable


def check_record(
    run: Optional[dict], comparable: bool, split: str, rows: int,
    metric: str, value: float, scaled: Optional[float] = None
) -> dict:
    """
    推論パッケージの評価と実験の記録の比べを, 説明の check の形にする関数

    Parameters
    ----------
    run: Optional[dict]
        実験の状態
    comparable: bool
        記録と比べられるか
    split: str
        評価した分割
    rows: int
        評価した行 (件) の数
    metric: str
        指標
    value: float
        推論パッケージで求めた値
    scaled: Optional[float] = None
        目的変数の単位を変えたデータセットの, 変えた後の単位で求めた値

    Returns
    ----------
    check: dict
        split, rows, metric, value, recorded, matches. 記録が変えた後の単位
        なら, 単位の違う value と並べないように recorded は None にし, 比べた
        2 つの値を scaled (value と recorded) に入れる
    """
    # 比べられれば, 記録との差の割合が許す範囲か
    recorded, matches = None, None
    if comparable and run is not None:
        recorded = float(run["best_value"])
        matches = near_record(value, recorded)
    check = {
        "split": split, "rows": int(rows), "metric": metric,
        "value": float(value), "recorded": recorded, "matches": matches,
    }

    # 元の単位で合わなければ, 変えた後の単位で比べる
    if scaled is not None and recorded is not None and not matches:
        check.update({
            "recorded": None, "matches": near_record(scaled, recorded),
            "scaled": {"value": float(scaled), "recorded": recorded},
        })

    return check


def near_record(value: float, recorded: float) -> bool:
    """
    推論パッケージで求めた値が, 実験の記録と合うとみなせるかを返す関数

    Parameters
    ----------
    value: float
        推論パッケージで求めた値
    recorded: float
        実験の記録

    Returns
    ----------
    near: bool
        差の割合が CHECK_TOLERANCE までか
    """
    gap = abs(value - recorded) / max(abs(recorded), 1e-12)
    near = bool(gap <= CHECK_TOLERANCE)

    return near


def check_note(check: dict) -> str:
    """
    実験の記録と合わない評価の注意の文を返す関数

    Parameters
    ----------
    check: dict
        check_against_run の結果

    Returns
    ----------
    note: str
        注意の文
    """
    # 前処理の外でしたことの書き忘れを疑う
    pair = check.get("scaled") or check
    unit = " (前処理の後の単位)" if "scaled" in check else ""
    note = (
        f"{check['split']} の分割を推論パッケージで推論した {check['metric']} "
        f"{pair['value']:.4g}{unit} が、実験の記録 {pair['recorded']:.4g} と"
        "合いません。学習のスクリプトが前処理の外でしたこと (並びの先頭の"
        "番号 prepend、目的の値の標準化 target_scale など) を推論パッケージに書いたか"
        "確認してください (学習のスクリプトが指標を元の単位でない値や違う"
        "決まりで求めている場合も合いません)。"
    )

    return note


def item_fields(
    dataset: ItemDataset, role: Optional[str], form: Optional[str],
    options: Optional[dict], target: Optional[dict], items: Optional[dict]
) -> tuple[dict, dict]:
    """
    バージョン 2 のデータセットから, 推論パッケージの役割, 出力の形, 正解, 1 件の扱いを
    決める関数

    Parameters
    ----------
    dataset: ItemDataset
        バージョン 2 のデータセット
    role: Optional[str]
        役割 (省くとデータセットの role)
    form: Optional[str]
        出力の形 (省くと正解の種類)
    options: Optional[dict]
        出力の形ごとの欄 (省いた領域の classes は値の名前)
    target: Optional[dict]
        正解の種類と出どころ (省くとデータセットの target)
    items: Optional[dict]
        1 件の扱い (省いた欄はデータセットから)

    Returns
    ----------
    fields: tuple[dict, dict]
        role, output, target の辞書と items

    Raises
    ----------
    ValueError
        予測の領域か点群のデータセットでない場合と, 出力の形が正解の
        種類と違う場合
    """
    # 作れるのは予測で, 正解の種類が領域か点群のものだけ
    from ml_inference.items import item_form, resolve_items

    described = dataset.info.get("target") or {}
    kind = item_form(dataset)
    form = form or kind
    if form != kind:
        raise ValueError(
            f"出力の形 {form} は正解の種類 {kind} と同じにしてください。"
        )

    # 1 件の扱いと, 正解と領域のクラスの名前の既定
    resolved, names = resolve_items(dataset, form, items)
    if target is None:
        target = {"kind": kind}
        if described.get("origin") is not None:
            target["origin"] = described["origin"]
    options = dict(options or {})
    if names is not None and "classes" not in options:
        options["classes"] = names
    kinds = output_fields(
        "", role or "predict", form, options, target
    )
    fields = (kinds, resolved)

    return fields


def item_batches(
    bundle: Bundle, dataset: ItemDataset, split: str, start: int,
    stop: int
) -> tuple[list, list]:
    """
    分割の件に学習と同じ扱いをかけ, 入力と比べる正解を返す関数

    Parameters
    ----------
    bundle: Bundle
        作っている推論パッケージ
    dataset: ItemDataset
        バージョン 2 のデータセット
    split: str
        分割の名前
    start: int
        最初の件
    stop: int
        最後の件の次

    Returns
    ----------
    batches: tuple[list, list]
        件ごとのモデルの入力の配列と, 比べる正解 (領域の値か点. 正解の
        項目が無ければ None)
    """
    # 件の位置は分割の中の番号 (点を選ぶ乱数に使う)
    from ml_inference.items import prepare_item, target_points

    items = bundle.info["items"]
    part = dataset.split(split)
    arrays, truths = [], []
    for position in range(start, stop):
        item = part[position]
        array, rng = prepare_item(items, item[items["input"]], position)
        arrays.append(array)
        truth = item.get(items["target"]) if items.get("target") else None
        if truth is not None and bundle.form == "point_cloud":
            truth = target_points(items, truth, rng)
        truths.append(truth)
    batches = (arrays, truths)

    return batches


def check_item_sample(bundle: Bundle, dataset: ItemDataset) -> None:
    """
    バージョン 2 のデータセットの学習用の見本を推論し, 出力の形を確かめる関数

    Parameters
    ----------
    bundle: Bundle
        作っている推論パッケージ
    dataset: ItemDataset
        バージョン 2 のデータセット

    Returns
    ----------
    None

    Raises
    ----------
    ValueError
        見本を扱えない場合と, モデルに渡せない場合, 出力の形が合わない
        場合
    """
    # 予測の関数はこのモジュールを読むので, 使うときに読み込む
    from ml_inference.predict import infer_arrays

    # 学習用の最初の数件 (分割の名前は train を優先)
    splits = list(dataset.info.get("splits") or {})
    if not splits:
        raise ValueError("データセットに件がありません。")
    split = "train" if "train" in splits else splits[0]
    count = min(SAMPLE_ROWS, len(dataset.split(split)))
    try:
        arrays, _ = item_batches(bundle, dataset, split, 0, count)
        infer_arrays(bundle, arrays, 64, "cpu")
    except ValueError:
        raise
    except Exception as error:
        text = inner(error)
        text = text if len(text) <= 300 else text[:300] + " …"
        hint = (
            "重みが定義と合いません。学習に使った定義と重みの組を選んで"
            "ください" if "state_dict" in text else
            "1 件の扱い (items) と定義の入力の形を確認してください"
        )
        raise ValueError(
            f"見本の推論に失敗しました ({type(error).__name__}: {text})。"
            f"{hint}。"
        ) from error


def check_items_against_run(
    bundle: Bundle, dataset: ItemDataset, run: Optional[dict]
) -> Optional[dict]:
    """
    バージョン 2 のデータセットの分割を推論パッケージで推論した評価を, 実験の記録と比べる
    関数

    1 件の扱い (点の数, 選ぶ乱数, 領域の値) の書き違いは, 形が合っても
    予測を黙って変える. 検証用の分割の IoU か Chamfer 距離が, 実験の記録
    (ベストの値) と合うかで見つける

    Parameters
    ----------
    bundle: Bundle
        作っている推論パッケージ
    dataset: ItemDataset
        バージョン 2 のデータセット
    run: Optional[dict]
        実験の状態 (run_summary の結果)

    Returns
    ----------
    check: Optional[dict]
        split, rows, metric, value, recorded, matches (正解の項目か分割が
        無ければ None)
    """
    # 予測の関数はこのモジュールを読むので, 使うときに読み込む
    from ml_inference.items import chamfer, mask_counts, mean_iou
    from ml_inference.predict import infer_arrays

    # 検証用の分割 (無ければテスト用, 学習用) と指標
    splits = dataset.info.get("splits") or {}
    split = next((s for s in ("valid", "test", "train") if s in splits),
                 None)
    if split is None or not bundle.info["items"].get("target"):
        return None
    total = len(dataset.split(split))
    if total == 0:
        return None
    metric = ITEM_METRICS[bundle.form]
    comparable = comparable_run(run, split, total, metric)
    rows = total if comparable else min(total, CHECK_SAMPLE_ROWS)

    # 少しずつ推論して, 画素数か距離の合計だけを積み上げる (正規化した
    # 座標のまま比べる)
    values = bundle.mask_values or []
    counts = np.zeros((3, len(values)))
    distance = 0.0
    for start in range(0, rows, CHECK_BATCH):
        stop = min(rows, start + CHECK_BATCH)
        arrays, truths = item_batches(bundle, dataset, split, start, stop)
        outputs, _ = infer_arrays(bundle, arrays, CHECK_BATCH, "cpu")
        for output, truth in zip(outputs, truths):
            if bundle.form == "mask":
                counts += mask_counts(output, np.asarray(truth), values)
            else:
                distance += chamfer(output, truth)
    value = mean_iou(counts, values) if bundle.form == "mask" else (
        distance / rows
    )
    check = check_record(run, comparable, split, rows, metric, value)

    return check


def measure_items(
    bundle: Bundle, dataset: ItemDataset, run: Optional[dict], info: dict
) -> None:
    """
    バージョン 2 のデータセットの推論パッケージの, 記録との比べを測る関数

    Parameters
    ----------
    bundle: Bundle
        作っている推論パッケージ
    dataset: ItemDataset
        バージョン 2 のデータセット
    run: Optional[dict]
        実験の状態
    info: dict
        書き足す inference.yaml の中身 (check, uncertainty, notes)

    Returns
    ----------
    None
    """
    # 記録との比べは注意のためなので, 失敗しても作るのは止めない. 予測誤差
    # は列の出力だけ
    info["uncertainty"] = None
    try:
        info["check"] = check_items_against_run(bundle, dataset, run)
    except Exception as error:
        info["check"] = None
        info["notes"].append(
            f"検証用の分割を推論して記録と比べられませんでした ({inner(error)})。"
        )
    if info["check"] and info["check"]["matches"] is False:
        info["notes"].append(item_check_note(info["check"]))


def item_check_note(check: dict) -> str:
    """
    バージョン 2 のデータセットの推論パッケージの, 記録と合わない評価の注意の文を返す関数

    Parameters
    ----------
    check: dict
        check_items_against_run の結果

    Returns
    ----------
    note: str
        注意の文
    """
    # 1 件の扱いの書き違いを疑う
    note = (
        f"{check['split']} の分割を推論パッケージで推論した {check['metric']} "
        f"{check['value']:.4g} が、実験の記録 {check['recorded']:.4g} と"
        "合いません。1 件の扱い (items の prepare、点の数 points と "
        "target_points、乱数の種 seed、領域の値 values) が学習のスクリプト"
        "と同じか確認してください (学習のスクリプトが指標を違う決まりで"
        "求めている場合も合いません)。"
    )

    return note

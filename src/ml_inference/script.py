"""
自分で書いた入口の推論パッケージ (バージョン 19. script)

使う人が書いた推論の入口 (Python の関数) と, 入口と一緒に写したファイルと
重みを持つ推論パッケージを作り, 入口を学習の環境の Python の別のプロセスで
動かして, 入口が書いた結果を信頼しないデータとして読む. 入口が使う書き出しの
関数 (write_script_result) は学習の環境で読むので, このモジュールは標準の
ライブラリと numpy, pandas, PyYAML だけを読む
"""

from dataclasses import dataclass
import datetime as dt
import hashlib
import io
import keyword
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import signal
import stat
import subprocess
import tempfile
from typing import Any, Iterable, Optional, Union

import numpy as np
import pandas as pd
import yaml

from ml_inference.names import FORM_NAMES

# 推論パッケージ (inference.yaml) と結果 (result.yaml) のバージョン
SCRIPT_BUNDLE_VERSION = 19
SCRIPT_RESULT_VERSION = 6

# 結果の種類 (result.yaml の kind)
SCRIPT_KIND = "script"

# 推論パッケージの中の置き場所 (写したファイルと重み)
CODE_DIR = "code"
WEIGHTS_DIR = "weights"

# 役割 (bundle.py の ROLES と同じ値. bundle.py は ML-EDA を読むので写す)
SCRIPT_ROLES = ("predict", "generate", "rank", "group", "effect")

# 1 件ごとの数の向き (大きいほど良い, 小さいほど良い. 無しは向きの無い数)
DIRECTIONS = ("higher", "lower")

# 予測の表の決まった列 (件の名前, 正解の組, 状態, 理由, 出力の中身の場所)
ITEM_COLUMN = "item"
GROUP_COLUMN = "group"
STATUS_COLUMN = "status"
REASON_COLUMN = "reason"
ARTIFACT_COLUMN = "artifact"
FIXED_COLUMNS = (ITEM_COLUMN, GROUP_COLUMN, STATUS_COLUMN, REASON_COLUMN,
                 ARTIFACT_COLUMN)

# 行の状態 (predict.py の OK と SKIPPED と同じ値)
OK = "ok"
SKIPPED = "skipped"

# 出力の中身の置き場所と, 1 件のファイルの名前 (行の位置の 6 桁と拡張子)
ARTIFACTS_DIR = "artifacts"
ARTIFACT_NAME = re.compile(r"^[0-9]{6}\.[a-z0-9]{1,10}$")
ARTIFACT_SUFFIX = re.compile(r"^\.[a-z0-9]{1,10}$")

# 数の列の名前 (決まった列と重ならない, 空白と区切りの無い名前)
MEASURE_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_.-]{0,63}$")

# 入口が書いた結果を読むときの大きさの上限 (バイト)
MAX_META_BYTES = 1 << 20
MAX_TABLE_BYTES = 64 << 20
MAX_ARTIFACT_BYTES = 4 << 30

# 入口を動かす時間の上限 (秒) と, 呼ぶ側の画面に返す出力の末尾の文字数
DEFAULT_TIMEOUT = 600.0
OUTPUT_TAIL = 4000

# 子のプロセスに渡さない環境変数 (Python の設定と, ML-Studio と各段階の
# 設定やトークン. 各段階の環境変数は全て ML_ で始まる)
DROPPED_ENV = ("VIRTUAL_ENV", "PYTHONPATH", "PYTHONHOME", "PYTHONSTARTUP")
DROPPED_ENV_PREFIX = "ML_"

# 子のプロセスで入口を読み込んで呼ぶコード (引数は, 写したファイルの
# ディレクトリ, 入口のモジュールの名前, 関数の名前, 推論パッケージ,
# 推論するデータ, 書き出し先)
RUNNER = """
import importlib
import sys
from pathlib import Path

code, module, function, bundle, source, output = sys.argv[1:7]
sys.path.insert(0, code)
entry = getattr(importlib.import_module(module), function)
entry(Path(bundle), Path(source), Path(output))
"""


# 入口を動かすことを承知した記録が無いか, 中身が替わった場合のエラー
class ScriptNotApprovedError(PermissionError):
    pass


# 入口が 0 以外の終了コードで終わった場合のエラー
class ScriptFailedError(RuntimeError):
    def __init__(self, message: str, returncode: int, output: str):
        # 親クラスのコンストラクタを呼び出す
        super(ScriptFailedError, self).__init__(message)

        # 終了コードと出力の末尾を保存
        self.returncode = returncode
        self.output = output


@dataclass
class ScriptBundle:
    # 推論パッケージのディレクトリ
    path: Path
    # inference.yaml の中身
    info: dict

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
            output.form の値
        """
        # 作るときに確かめた出力の形
        form = str(self.info["output"]["form"])

        return form

    @property
    def measures(self) -> dict:
        """
        1 件ごとの数の説明を返す関数

        Parameters
        ----------
        None

        Returns
        ----------
        measures: dict
            数の列の名前から説明 (label, direction, unit) への対応
        """
        # 数の無い推論パッケージは空
        measures = dict(self.info["script"].get("measures") or {})

        return measures


def file_sha256(path: Path) -> str:
    """
    ファイルの sha256 を返す関数

    Parameters
    ----------
    path: Path
        ファイル

    Returns
    ----------
    digest: str
        16 進数の sha256
    """
    # 大きい重みも読めるように 1 MiB ずつ
    hasher = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            hasher.update(block)
    digest = hasher.hexdigest()

    return digest


def regular_file(path: Path, what: str) -> Path:
    """
    リンクでない普通のファイルかを確かめる関数

    Parameters
    ----------
    path: Path
        ファイル
    what: str
        エラーの文に出す名前

    Returns
    ----------
    path: Path
        確かめたファイル

    Raises
    ----------
    ValueError
        リンクの場合, 普通のファイルでない場合
    FileNotFoundError
        無い場合
    """
    # リンクは辿らない (指す先を写すと, 選んだものと別のファイルが入るため)
    if path.is_symlink():
        raise ValueError(f"{what} {path} はリンクです。リンクの先のファイルを選んでください。")
    if not path.exists():
        raise FileNotFoundError(f"{what} {path} がありません。")
    if not stat.S_ISREG(path.lstat().st_mode):
        raise ValueError(f"{what} {path} は普通のファイルではありません。")

    return path


def project_file(project: Path, name: Union[str, Path]) -> PurePosixPath:
    """
    学習のプロジェクトの中のファイルを, プロジェクトからの相対パスにする関数

    Parameters
    ----------
    project: Path
        学習のプロジェクトのディレクトリ (実パス)
    name: Union[str, Path]
        ファイル (プロジェクトからの相対パスか, 中を指す絶対パス)

    Returns
    ----------
    relative: PurePosixPath
        プロジェクトからの相対パス

    Raises
    ----------
    ValueError
        プロジェクトの外を指す場合, リンクの場合
    """
    # 外を指すパスの禁止 (写す範囲を使う人が選んだ所に限る. 最後の部分の
    # リンクは regular_file で断り, 途中のリンクは辿った先で中かを見る)
    given = Path(name).expanduser()
    path = given if given.is_absolute() else project / given
    regular_file(path, "ファイル")
    try:
        relative = path.resolve().relative_to(project)
    except ValueError:
        raise ValueError(
            f"ファイル {given} は学習のプロジェクト {project} の外にあります。"
        ) from None
    relative_posix = PurePosixPath(*relative.parts)

    return relative_posix


def check_measures(measures: Any) -> dict:
    """
    1 件ごとの数の説明の形を確かめる関数

    Parameters
    ----------
    measures: Any
        数の列の名前から説明 (label, direction, unit) への対応

    Returns
    ----------
    checked: dict
        確かめた説明 (label と unit は文字列か None, direction は higher,
        lower, None のどれか)

    Raises
    ----------
    ValueError
        形が違う場合
    """
    # 名前と 3 つの項目
    if measures is None:
        return {}
    if not isinstance(measures, dict):
        raise ValueError("1 件ごとの数の説明は、列の名前から説明への対応にしてください。")
    checked = {}
    for name, spec in measures.items():
        if not isinstance(name, str) or not MEASURE_NAME.match(name) or (
            name in FIXED_COLUMNS
        ):
            raise ValueError(
                f"数の列の名前 {name!r} は使えません (英字か _ で始まる英数字と "
                f"_ . - の 64 文字まで。{'、'.join(FIXED_COLUMNS)} は除く)。"
            )
        spec = spec or {}
        if not isinstance(spec, dict) or set(spec) - {
            "label", "direction", "unit"
        }:
            raise ValueError(
                f"数の列 {name} の説明は label、direction、unit だけを持つ"
                "対応にしてください。"
            )
        direction = spec.get("direction")
        if direction not in (None, *DIRECTIONS):
            raise ValueError(
                f"数の列 {name} の direction は {'、'.join(DIRECTIONS)} の"
                "どちらかにするか、省いてください。"
            )
        for key in ("label", "unit"):
            if spec.get(key) is not None and not isinstance(spec[key], str):
                raise ValueError(f"数の列 {name} の {key} は文字列にしてください。")
        checked[name] = {
            "label": spec.get("label") or name,
            "direction": direction,
            "unit": spec.get("unit"),
        }

    return checked


def check_external(external: Any) -> list:
    """
    入口が使う外部の重みとコードの記録の形を確かめる関数

    Parameters
    ----------
    external: Any
        記録の並び (1 件は name と, 任意の source, license, url の文字列)

    Returns
    ----------
    records: list
        確かめた記録

    Raises
    ----------
    ValueError
        形が違う場合
    """
    # 1 件ごとに文字列の項目だけ
    if external is None:
        return []
    if not isinstance(external, list):
        raise ValueError("外部の重みとコードの記録は並びにしてください。")
    keys = {"name", "source", "license", "url"}
    records = []
    for record in external:
        if not isinstance(record, dict) or not isinstance(
            record.get("name"), str
        ) or set(record) - keys or not all(
            isinstance(value, str) for value in record.values()
        ):
            raise ValueError(
                "外部の重みとコードの記録は、name と、任意の source、license、"
                "url を文字列で持つ対応にしてください。"
            )
        records.append(dict(record))

    return records


def make_script_bundle(
    path: Union[str, Path], project: Union[str, Path], entry: Union[str, Path],
    files: Iterable[Union[str, Path]], weights: Iterable[Union[str, Path]],
    form: str, input_kind: str, function: str = "predict",
    measures: Optional[dict] = None, role: str = "predict",
    run: Optional[Union[str, Path]] = None, external: Optional[list] = None,
    name: Optional[str] = None
) -> ScriptBundle:
    """
    自分で書いた入口の推論パッケージを作る関数

    Parameters
    ----------
    path: Union[str, Path]
        作る推論パッケージのディレクトリ (無いか空)
    project: Union[str, Path]
        学習のプロジェクトのディレクトリ
    entry: Union[str, Path]
        推論の入口のファイル (files の 1 つ)
    files: Iterable[Union[str, Path]]
        入口と一緒に写すファイル (プロジェクトの中. 構成を保って code/ に写す)
    weights: Iterable[Union[str, Path]]
        重みのファイル (名前のまま weights/ に写す)
    form: str
        出力の形 (FORM_NAMES の名前)
    input_kind: str
        受け取るデータの種類 (音声のフォルダ, 画像など. 画面に出す説明)
    function: str = "predict"
        入口の関数の名前
    measures: Optional[dict] = None
        1 件ごとの数の説明 (列の名前から label, direction, unit)
    role: str = "predict"
        役割
    run: Optional[Union[str, Path]] = None
        元の実験のディレクトリ (記録に残す)
    external: Optional[list] = None
        入口が使う外部の重みとコードの出どころとライセンスの記録
    name: Optional[str] = None
        推論パッケージの名前 (省くとディレクトリの名前)

    Returns
    ----------
    bundle: ScriptBundle
        作った推論パッケージ

    Raises
    ----------
    FileExistsError
        作る先が空でない場合
    ValueError
        引数の形が違う場合, ファイルがプロジェクトの外を指す場合
    """
    # 引数の形
    root = Path(path).expanduser()
    if root.exists() and (not root.is_dir() or any(root.iterdir())):
        raise FileExistsError(f"{root} は空のディレクトリではありません。")
    if form not in FORM_NAMES:
        raise ValueError(
            f"出力の形 {form} は使えません ({'、'.join(FORM_NAMES)} のどれか)。"
        )
    if role not in SCRIPT_ROLES:
        raise ValueError(
            f"役割 {role} は使えません ({'、'.join(SCRIPT_ROLES)} のどれか)。"
        )
    if not function.isidentifier() or keyword.iskeyword(function):
        raise ValueError(f"入口の関数の名前 {function!r} は Python の名前ではありません。")
    if not isinstance(input_kind, str) or not input_kind.strip():
        raise ValueError("受け取るデータの種類を書いてください。")
    checked = check_measures(measures)
    records = check_external(external)

    # 写すファイル (入口は .py で, 写すファイルに含む)
    base = Path(project).expanduser().resolve()
    if not base.is_dir():
        raise FileNotFoundError(f"学習のプロジェクト {base} がありません。")
    copied = sorted({project_file(base, f) for f in files})
    entry_file = project_file(base, entry)
    if entry_file.suffix != ".py" or entry_file not in copied:
        raise ValueError(
            f"入口 {entry_file} は、一緒に写す .py のファイルの 1 つにしてください。"
        )
    if not all(
        part.isidentifier() for part in entry_file.with_suffix("").parts
    ):
        raise ValueError(
            f"入口 {entry_file} は Python のモジュールとして読めない名前です。"
        )
    weight_files = [
        regular_file(Path(w).expanduser().resolve(), "重み") for w in weights
    ]
    names = [w.name for w in weight_files]
    if not weight_files or len(set(names)) != len(names):
        raise ValueError("重みのファイルを 1 つ以上、名前が重ならないように選んでください。")

    # 写して sha256 を記録
    root.mkdir(parents=True, exist_ok=True)
    code_records = []
    for relative in copied:
        target = root / CODE_DIR / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(base / relative, target)
        code_records.append({
            "path": f"{CODE_DIR}/{relative}", "sha256": file_sha256(target)
        })
    weight_records = []
    for weight in weight_files:
        target = root / WEIGHTS_DIR / weight.name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(weight, target)
        weight_records.append({
            "path": f"{WEIGHTS_DIR}/{weight.name}",
            "sha256": file_sha256(target)
        })

    # 元の実験の記録 (学習の状態. 重みは推論パッケージに写したものを使う)
    run_record = None
    if run is not None:
        from ml_inference.bundle import run_summary

        run_record = run_summary(Path(run).expanduser())

    # 説明
    info = {
        "format_version": SCRIPT_BUNDLE_VERSION,
        "name": name or root.resolve().name,
        "created_at": dt.datetime.now().astimezone().isoformat(),
        "role": role,
        "output": {"form": form},
        "script": {
            "entry": {
                "file": f"{CODE_DIR}/{entry_file}", "function": function
            },
            "input": {"kind": input_kind.strip()},
            "files": code_records,
            "weights": weight_records,
            "measures": checked,
            "external": records,
        },
        "run": run_record,
        "notes": [] if records else ["ライセンスの記録がありません。"],
    }
    (root / "inference.yaml").write_text(
        yaml.safe_dump(info, allow_unicode=True, sort_keys=False),
        encoding="utf-8"
    )
    bundle = load_script_bundle(root)

    return bundle


def inside_bundle(root: Path, relative: Any) -> Path:
    """
    推論パッケージの中のパスを解決する関数 (外を指すパスとリンクは禁止)

    Parameters
    ----------
    root: Path
        推論パッケージのディレクトリ (実パス)
    relative: Any
        推論パッケージからの相対パス

    Returns
    ----------
    path: Path
        推論パッケージの中の普通のファイル

    Raises
    ----------
    ValueError
        外を指す場合, リンクの場合
    """
    # 相対パスで, 実パスが中にあること
    text = str(relative)
    parts = PurePosixPath(text).parts
    if not parts or PurePosixPath(text).is_absolute() or ".." in parts:
        raise ValueError(f"推論パッケージの外を指すパスです ({text})。")
    path = root.joinpath(*parts)
    regular_file(path, "推論パッケージの中のファイル")
    if path.resolve() != path:
        raise ValueError(f"推論パッケージの中のパス {text} がリンクを通ります。")

    return path


def load_script_bundle(path: Union[str, Path]) -> ScriptBundle:
    """
    自分で書いた入口の推論パッケージを読む関数 (入口は読み込まない)

    Parameters
    ----------
    path: Union[str, Path]
        推論パッケージのディレクトリ

    Returns
    ----------
    bundle: ScriptBundle
        推論パッケージ

    Raises
    ----------
    FileNotFoundError
        inference.yaml か, 記録したファイルが無い場合
    ValueError
        この種類でない場合, 形が違う場合, ファイルが記録と違う場合
    """
    # 説明とバージョン
    root = Path(path).expanduser().resolve()
    file = root / "inference.yaml"
    if not file.is_file():
        raise FileNotFoundError(f"{root} に inference.yaml がありません。")
    info = yaml.safe_load(file.read_text(encoding="utf-8"))
    if not isinstance(info, dict) or info.get("format_version") != (
        SCRIPT_BUNDLE_VERSION
    ) or not isinstance(info.get("script"), dict):
        raise ValueError(f"{root} は自分で書いた入口の推論パッケージではありません。")
    script = info["script"]
    if (info.get("output") or {}).get("form") not in FORM_NAMES:
        raise ValueError("inference.yaml の output.form が使えない形です。")
    entry = script.get("entry") or {}
    if not isinstance(entry.get("function"), str) or not (
        entry["function"].isidentifier()
    ):
        raise ValueError(
            "inference.yaml の script.entry.function が関数の名前ではありません。"
        )
    check_measures(script.get("measures"))

    # 記録したファイルが中にあり, 中身が記録と同じこと
    records = list(script.get("files") or []) + list(
        script.get("weights") or []
    )
    for record in records:
        if not isinstance(record, dict):
            raise ValueError("inference.yaml の script のファイルの記録の形が違います。")
        found = inside_bundle(root, record.get("path"))
        if file_sha256(found) != record.get("sha256"):
            raise ValueError(
                f"{record['path']} が推論パッケージを作ったときと違います。"
                "推論パッケージを作り直してください。"
            )
    if entry.get("file") not in [r.get("path") for r in script["files"]]:
        raise ValueError("入口のファイルが、写したファイルの記録にありません。")
    bundle = ScriptBundle(path=root, info=info)

    return bundle


def script_fingerprint(bundle: Union[ScriptBundle, str, Path]) -> str:
    """
    入口を動かす承知に結び付ける値を返す関数

    入口, 写したファイル, 重みの中身を今のディスクから読んで作る. どれか 1 つ
    でも変われば値が変わるので, 呼ぶ側はこの値を承知と一緒に覚えておき,
    run_script_bundle に渡す

    Parameters
    ----------
    bundle: Union[ScriptBundle, str, Path]
        推論パッケージ (ディレクトリを渡すと読む)

    Returns
    ----------
    fingerprint: str
        16 進数の sha256
    """
    # 入口の関数の名前と, ファイルごとの場所と中身の sha256
    if not isinstance(bundle, ScriptBundle):
        bundle = load_script_bundle(bundle)
    script = bundle.info["script"]
    hasher = hashlib.sha256()
    hasher.update(
        f"{script['entry']['file']}:{script['entry']['function']}\n".encode()
    )
    for record in sorted(
        script["files"] + script["weights"], key=lambda r: str(r["path"])
    ):
        digest = file_sha256(inside_bundle(bundle.path, record["path"]))
        hasher.update(f"{record['path']}:{digest}\n".encode())
    fingerprint = hasher.hexdigest()

    return fingerprint


def child_env(extra: Optional[dict] = None) -> dict:
    """
    入口を動かすプロセスの環境変数を作る関数

    Parameters
    ----------
    extra: Optional[dict] = None
        足す環境変数 (呼ぶ側が渡すもの. ML_ で始まる名前も渡せる)

    Returns
    ----------
    env: dict
        環境変数 (Python の設定と, ML_ で始まる各段階の設定とトークンを除く)
    """
    # 呼ぶ側の Python の設定と各段階の環境変数の除外
    env = {
        key: value for key, value in os.environ.items()
        if key not in DROPPED_ENV and not key.startswith(DROPPED_ENV_PREFIX)
    }
    env.update({str(k): str(v) for k, v in (extra or {}).items()})
    env["PYTHONUNBUFFERED"] = "1"

    return env


def stop_group(pid: int) -> None:
    """
    入口のプロセスのグループを全て止める関数

    Parameters
    ----------
    pid: int
        グループの先頭のプロセスの ID

    Returns
    ----------
    None
    """
    # 入口が起こした別のプロセスも止める (既に無ければ何もしない)
    try:
        os.killpg(pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass


def run_script_bundle(
    bundle: Union[ScriptBundle, str, Path], source: Union[str, Path],
    output: Union[str, Path], python: Union[str, Path],
    approved: Optional[str], timeout: float = DEFAULT_TIMEOUT,
    env: Optional[dict] = None
) -> dict:
    """
    入口を学習の環境の Python の別のプロセスで動かし, 書いた結果を読む関数

    入口は使う人と同じ権限で動く (別のプロセスは隔離ではない). 呼ぶ側は, 使う
    人が動かすことを承知したときの script_fingerprint の値を approved に渡す.
    値が無いか今の中身と違えば動かさない

    Parameters
    ----------
    bundle: Union[ScriptBundle, str, Path]
        推論パッケージ
    source: Union[str, Path]
        推論するデータ (ファイルかフォルダ)
    output: Union[str, Path]
        書き出し先 (無いか空のディレクトリ)
    python: Union[str, Path]
        学習の環境の Python
    approved: Optional[str]
        使う人が承知したときの script_fingerprint の値
    timeout: float = DEFAULT_TIMEOUT
        時間の上限 (秒)
    env: Optional[dict] = None
        子のプロセスに足す環境変数

    Returns
    ----------
    result: dict
        read_script_result の結果

    Raises
    ----------
    ScriptNotApprovedError
        承知の値が無いか, 今の中身と違う場合
    ScriptFailedError
        入口が 0 以外の終了コードで終わった場合
    TimeoutError
        時間の上限を超えた場合
    """
    # 承知の確認 (動かす前に, 今のディスクの中身で)
    if not isinstance(bundle, ScriptBundle):
        bundle = load_script_bundle(bundle)
    if not approved or approved != script_fingerprint(bundle):
        raise ScriptNotApprovedError(
            "このパッケージは Python のコードを動かします。中身を確認して、"
            "動かすことを承知してから推論してください。"
        )

    # 書き出し先とデータと Python
    out = Path(output).expanduser().resolve()
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise FileExistsError(f"書き出し先 {out} は空のディレクトリではありません。")
    data = Path(source).expanduser().resolve()
    if not data.exists():
        raise FileNotFoundError(f"推論するデータ {data} がありません。")
    executable = Path(python).expanduser()
    if not executable.is_file():
        raise FileNotFoundError(f"学習の環境の Python {executable} がありません。")
    out.mkdir(parents=True, exist_ok=True)

    # 別のプロセスのグループで起動し, 終わった後も時間切れもグループごと停止
    code = bundle.path / CODE_DIR
    entry = PurePosixPath(bundle.info["script"]["entry"]["file"])
    module = ".".join(entry.relative_to(CODE_DIR).with_suffix("").parts)
    command = [
        str(executable), "-c", RUNNER, str(code), module,
        bundle.info["script"]["entry"]["function"], str(bundle.path),
        str(data), str(out)
    ]
    with tempfile.TemporaryFile() as log:
        process = subprocess.Popen(
            command, cwd=code, env=child_env(env), stdin=subprocess.DEVNULL,
            stdout=log, stderr=subprocess.STDOUT, start_new_session=True
        )
        try:
            returncode = process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            stop_group(process.pid)
            process.wait()
            raise TimeoutError(
                f"推論の入口が {timeout:g} 秒で終わらなかったので止めました。"
            ) from None
        finally:
            stop_group(process.pid)
        log.seek(0, os.SEEK_END)
        log.seek(max(0, log.tell() - OUTPUT_TAIL * 4))
        tail = log.read().decode("utf-8", errors="replace")[-OUTPUT_TAIL:]
    if returncode != 0:
        last = ([line for line in tail.splitlines() if line.strip()]
                or ["出力無し"])[-1].strip()
        raise ScriptFailedError(
            f"推論の入口がエラーで終わりました (終了コード {returncode}。"
            f"出力の最後の行: {last})。", returncode, tail
        )
    result = read_script_result(out)

    return result


def write_script_result(
    bundle: Union[str, Path], output: Union[str, Path],
    rows: Iterable[dict], source: Optional[str] = None
) -> Path:
    """
    入口が推論の結果を書き出す関数 (結果の形のバージョン 6)

    1 件は次の項目を持つ辞書. item (件の名前. 必須), output (出力の中身.
    配列は .npy に, ファイルのパスはそのファイルを写す), reason (予測
    しなかった理由. あれば output は書かない), group (正解の組の名前. 任意),
    推論パッケージに説明のある 1 件ごとの数の列

    Parameters
    ----------
    bundle: Union[str, Path]
        入口が受け取った推論パッケージのディレクトリ
    output: Union[str, Path]
        入口が受け取った書き出し先
    rows: Iterable[dict]
        1 件ごとの結果
    source: Optional[str] = None
        推論したデータの説明 (省くと書かない)

    Returns
    ----------
    root: Path
        書き出したディレクトリ

    Raises
    ----------
    ValueError
        1 件の形が違う場合
    """
    # 推論パッケージの出力の形と数の説明 (入口は動かしている最中なので
    # ファイルの中身は確かめない)
    info = yaml.safe_load(
        (Path(bundle) / "inference.yaml").read_text(encoding="utf-8")
    )
    form = str(info["output"]["form"])
    measures = check_measures(info["script"].get("measures"))
    root = Path(output)
    root.mkdir(parents=True, exist_ok=True)

    # 1 件ずつ表の行と出力の中身
    table, formats = [], set()
    for position, row in enumerate(rows):
        unknown = set(row) - {"item", "output", "reason", "group",
                              *measures}
        if unknown:
            raise ValueError(
                f"{position} 件目に知らない項目があります: "
                f"{'、'.join(sorted(map(str, unknown)))}。数の列は推論パッケージに"
                "説明を書いてから使ってください。"
            )
        if not isinstance(row.get("item"), str) or not row["item"]:
            raise ValueError(f"{position} 件目に件の名前 (item) がありません。")
        line = {
            ITEM_COLUMN: row["item"],
            GROUP_COLUMN: None if row.get("group") is None else str(
                row["group"]
            ),
            STATUS_COLUMN: SKIPPED if row.get("reason") else OK,
            REASON_COLUMN: row.get("reason") or None,
            ARTIFACT_COLUMN: None,
        }
        if not row.get("reason") and row.get("output") is not None:
            line[ARTIFACT_COLUMN] = place_output(root, position,
                                                 row["output"])
            formats.add(line[ARTIFACT_COLUMN].rsplit(".", 1)[1])
        for name in measures:
            value = row.get(name)
            line[name] = None if value is None else float(value)
        table.append(line)

    # 表と説明
    frame = pd.DataFrame(table, columns=[*FIXED_COLUMNS, *measures])
    frame.to_csv(root / "predictions.csv", index=False, encoding="utf-8-sig")
    done = int((frame[STATUS_COLUMN] == OK).sum())
    meta: dict = {
        "format_version": SCRIPT_RESULT_VERSION,
        "kind": SCRIPT_KIND,
        "bundle": info.get("name"),
        "source": source,
        "created_at": dt.datetime.now().astimezone().isoformat(),
        "form": form,
        "measures": measures,
        "artifacts": {
            "directory": ARTIFACTS_DIR,
            "column": ARTIFACT_COLUMN,
            "formats": sorted(formats),
            "form": form,
            "count": int(frame[ARTIFACT_COLUMN].notna().sum()),
        } if formats else None,
        "summary": {
            "rows": len(frame), "predicted": done,
            "skipped": len(frame) - done,
        },
    }
    (root / "result.yaml").write_text(
        yaml.safe_dump(meta, allow_unicode=True, sort_keys=False),
        encoding="utf-8"
    )

    return root


def place_output(root: Path, position: int, value: Any) -> str:
    """
    1 件の出力の中身を artifacts/ に置く関数

    Parameters
    ----------
    root: Path
        書き出し先
    position: int
        行の位置
    value: Any
        配列か, 課題で使う形式のファイルのパス

    Returns
    ----------
    relative: str
        書き出し先からの相対パス

    Raises
    ----------
    ValueError
        拡張子が使えない場合, 配列でもファイルでもない場合
    """
    # 配列は .npy, ファイルは拡張子のまま写す
    folder = root / ARTIFACTS_DIR
    folder.mkdir(exist_ok=True)
    if isinstance(value, (str, Path)):
        source = Path(value)
        suffix = source.suffix.lower()
        if not ARTIFACT_SUFFIX.match(suffix):
            raise ValueError(
                f"{position} 件目の出力のファイル {source.name} の拡張子は使えません "
                "(英小文字と数字の 10 文字まで)。"
            )
        name = f"{position:06d}{suffix}"
        shutil.copyfile(regular_file(source, "出力のファイル"),
                        folder / name)
    else:
        array = np.asarray(value)
        if array.dtype == object:
            raise ValueError(f"{position} 件目の出力は数の配列かファイルにしてください。")
        name = f"{position:06d}.npy"
        np.save(folder / name, array, allow_pickle=False)
    relative = f"{ARTIFACTS_DIR}/{name}"

    return relative


def read_bounded(dir_fd: int, name: str, limit: int, what: str) -> bytes:
    """
    ディレクトリの中の普通のファイルを, リンクを辿らずに上限まで読む関数

    Parameters
    ----------
    dir_fd: int
        開いたディレクトリ
    name: str
        ファイルの名前
    limit: int
        大きさの上限 (バイト)
    what: str
        エラーの文に出す名前

    Returns
    ----------
    data: bytes
        中身

    Raises
    ----------
    ValueError
        リンクの場合, 普通のファイルでない場合, 上限を超える場合
    FileNotFoundError
        無い場合
    """
    # リンクを辿らずに開き, 開いたものの種類と大きさを確かめる
    try:
        fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW, dir_fd=dir_fd)
    except FileNotFoundError:
        raise FileNotFoundError(f"結果に {what} がありません。") from None
    except OSError:
        raise ValueError(f"結果の {what} はリンクか、開けないファイルです。") from None
    with os.fdopen(fd, "rb") as handle:
        info = os.fstat(handle.fileno())
        if not stat.S_ISREG(info.st_mode):
            raise ValueError(f"結果の {what} は普通のファイルではありません。")
        if info.st_size > limit:
            raise ValueError(
                f"結果の {what} が大きすぎます ({info.st_size} バイト。"
                f"上限は {limit} バイト)。"
            )
        data = handle.read(limit + 1)
    if len(data) > limit:
        raise ValueError(f"結果の {what} が大きすぎます (上限は {limit} バイト)。")

    return data


def open_dir(name: Union[str, Path], dir_fd: Optional[int] = None) -> int:
    """
    リンクを辿らずにディレクトリを開く関数

    Parameters
    ----------
    name: Union[str, Path]
        ディレクトリ
    dir_fd: Optional[int] = None
        名前を解決する元のディレクトリ (省くと name をそのまま)

    Returns
    ----------
    fd: int
        開いたディレクトリ

    Raises
    ----------
    ValueError
        リンクの場合, ディレクトリでない場合
    """
    # O_NOFOLLOW と O_DIRECTORY で, 最後の部分のリンクとファイルを断る
    flags = os.O_RDONLY | os.O_NOFOLLOW | getattr(os, "O_DIRECTORY", 0)
    try:
        fd = os.open(name, flags, dir_fd=dir_fd)
    except OSError:
        raise ValueError(f"結果の {name} はリンクか、開けないディレクトリです。") from None
    if not stat.S_ISDIR(os.fstat(fd).st_mode):
        os.close(fd)
        raise ValueError(f"結果の {name} はディレクトリではありません。")

    return fd


def check_result_meta(meta: Any) -> dict:
    """
    入口が書いた result.yaml の形を確かめる関数

    Parameters
    ----------
    meta: Any
        読んだ result.yaml

    Returns
    ----------
    meta: dict
        確かめた中身 (measures は確かめた説明)

    Raises
    ----------
    ValueError
        形が違う場合
    """
    # バージョン, 種類, 出力の形, 数の説明, 出力の中身の記録
    if not isinstance(meta, dict) or meta.get("format_version") != (
        SCRIPT_RESULT_VERSION
    ) or meta.get("kind") != SCRIPT_KIND:
        raise ValueError("結果の result.yaml が、自分で書いた入口の結果の形ではありません。")
    if meta.get("form") not in FORM_NAMES:
        raise ValueError("結果の result.yaml の form が使えない形です。")
    meta = dict(meta)
    meta["measures"] = check_measures(meta.get("measures"))
    artifacts = meta.get("artifacts")
    if artifacts is not None and not (
        isinstance(artifacts, dict)
        and artifacts.get("directory") == ARTIFACTS_DIR
        and artifacts.get("column") == ARTIFACT_COLUMN
        and isinstance(artifacts.get("formats"), list)
    ):
        raise ValueError("結果の result.yaml の artifacts の形が違います。")
    for key in ("bundle", "source", "created_at"):
        if meta.get(key) is not None and not isinstance(meta[key], str):
            meta[key] = str(meta[key])

    return meta


def read_table(data: bytes, measures: dict) -> pd.DataFrame:
    """
    入口が書いた predictions.csv を, 決まった列の型で読む関数

    Parameters
    ----------
    data: bytes
        predictions.csv の中身
    measures: dict
        1 件ごとの数の説明

    Returns
    ----------
    frame: pd.DataFrame
        予測の表 (決まった列は文字列. 空の欄は欠損. 数の列は小数)

    Raises
    ----------
    ValueError
        列が違う場合, 状態の値が違う場合, 数の列に数でない値がある場合
    """
    # 列は決まった列と説明のある数の列だけ
    columns = [*FIXED_COLUMNS, *measures]
    try:
        frame = pd.read_csv(
            io.BytesIO(data), encoding="utf-8-sig", dtype=str,
            keep_default_na=False, na_values=[""]
        )
    except (ValueError, pd.errors.ParserError) as error:
        raise ValueError(
            f"結果の predictions.csv を読めません ({error})。"
        ) from None
    if list(frame.columns) != columns:
        raise ValueError(
            "結果の predictions.csv の列が違います (列は "
            f"{'、'.join(columns)} の順)。"
        )
    if frame[ITEM_COLUMN].isna().any():
        raise ValueError("結果の predictions.csv に件の名前の無い行があります。")
    if not frame[STATUS_COLUMN].isin([OK, SKIPPED]).all():
        raise ValueError(
            f"結果の predictions.csv の status は {OK} か {SKIPPED} にしてください。"
        )
    for name in measures:
        try:
            frame[name] = pd.to_numeric(frame[name], errors="raise").astype(
                float
            )
        except (ValueError, TypeError):
            raise ValueError(
                f"結果の predictions.csv の数の列 {name} に数でない値があります。"
            ) from None

    return frame


def read_script_result(
    path: Union[str, Path], max_table_bytes: int = MAX_TABLE_BYTES,
    max_artifact_bytes: int = MAX_ARTIFACT_BYTES
) -> dict:
    """
    入口が書いた結果を, 信頼しないデータとして読む関数

    リンクを辿らない. 表と説明と出力の中身の大きさに上限を置く. 表の artifact
    の列は artifacts/ の中の, 行の位置の名前のファイルだけを指せる

    Parameters
    ----------
    path: Union[str, Path]
        結果のディレクトリ
    max_table_bytes: int = MAX_TABLE_BYTES
        predictions.csv の大きさの上限 (バイト)
    max_artifact_bytes: int = MAX_ARTIFACT_BYTES
        出力の中身の合計の大きさの上限 (バイト)

    Returns
    ----------
    result: dict
        result.yaml の中身と, frame (予測の表), form (出力の形), directory
        (読んだ場所)

    Raises
    ----------
    ValueError
        形が違う場合, リンクがある場合, 大きさが上限を超える場合
    FileNotFoundError
        result.yaml, predictions.csv, 表が指す出力の中身が無い場合
    """
    # 説明と表 (結果のディレクトリそのもののリンクも辿らない)
    root = Path(path).expanduser().absolute()
    root_fd = open_dir(root)
    try:
        meta = check_result_meta(yaml.safe_load(
            read_bounded(root_fd, "result.yaml", MAX_META_BYTES,
                         "result.yaml").decode("utf-8")
        ))
        frame = read_table(
            read_bounded(root_fd, "predictions.csv", max_table_bytes,
                         "predictions.csv"),
            meta["measures"]
        )
        check_artifacts(root_fd, frame, meta, max_artifact_bytes)
    finally:
        os.close(root_fd)
    frame[ARTIFACT_COLUMN] = frame[ARTIFACT_COLUMN].fillna("")
    result = {
        **meta, "frame": frame, "form": meta["form"],
        "directory": str(root),
    }

    return result


def check_artifacts(
    root_fd: int, frame: pd.DataFrame, meta: dict, limit: int
) -> None:
    """
    表が指す出力の中身が artifacts/ の中の普通のファイルかを確かめる関数

    Parameters
    ----------
    root_fd: int
        開いた結果のディレクトリ
    frame: pd.DataFrame
        予測の表
    meta: dict
        確かめた result.yaml
    limit: int
        出力の中身の合計の大きさの上限 (バイト)

    Returns
    ----------
    None

    Raises
    ----------
    ValueError
        形の違うパス, リンク, 上限を超える大きさの場合
    FileNotFoundError
        表が指すファイルが無い場合
    """
    # 予測した行だけが, 自分の行の位置の名前を指す
    pointed = frame[ARTIFACT_COLUMN].dropna()
    if pointed.empty:
        return
    if meta.get("artifacts") is None:
        raise ValueError("結果の表が出力の中身を指していますが、result.yaml に記録がありません。")
    formats = set(map(str, meta["artifacts"]["formats"]))
    folder_fd = open_dir(ARTIFACTS_DIR, dir_fd=root_fd)
    try:
        total = 0
        for position, relative in pointed.items():
            parts = str(relative).split("/")
            if len(parts) != 2 or parts[0] != ARTIFACTS_DIR or not (
                ARTIFACT_NAME.match(parts[1])
            ) or not parts[1].startswith(f"{int(position):06d}.") or (
                parts[1].rsplit(".", 1)[1] not in formats
            ) or frame.at[position, STATUS_COLUMN] != OK:
                raise ValueError(
                    f"結果の表の {position} 行目の artifact {relative} は使えない"
                    "場所です。"
                )
            try:
                fd = os.open(parts[1], os.O_RDONLY | os.O_NOFOLLOW,
                             dir_fd=folder_fd)
            except FileNotFoundError:
                raise FileNotFoundError(f"結果に {relative} がありません。") from None
            except OSError:
                raise ValueError(f"結果の {relative} はリンクか、開けないファイルです。") from None
            try:
                info = os.fstat(fd)
            finally:
                os.close(fd)
            if not stat.S_ISREG(info.st_mode):
                raise ValueError(f"結果の {relative} は普通のファイルではありません。")
            total += info.st_size
            if total > limit:
                raise ValueError(
                    f"結果の出力の中身が大きすぎます (上限は {limit} バイト)。"
                )
    finally:
        os.close(folder_fd)

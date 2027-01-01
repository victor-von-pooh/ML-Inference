import os
from pathlib import Path
import re
import warnings
from importlib import metadata
from typing import Any, Optional

from ml_modelcontrol import get_unit

# コミットのハッシュ (Hugging Face の revision を固定した値)
HASH_PATTERN = re.compile(r"[0-9a-f]{40}")

# transformers の入れ方 (学習済みのモデルの前処理で書き出した推論パッケージに必要).
# extra の名前ではなくパッケージを挙げる. ML-Inference を submodule の path
# や git から入れたアプリの環境では, extra の形で入れ直しても何も入らない
# ため. 中身は extra huggingface と同じ
PRETRAINED_INSTALL = 'pip install "transformers>=4.40" "sentencepiece>=0.2"'


def model_steps(recipe: dict) -> list[dict]:
    """
    レシピの 1 件ごとの前処理のうち, 学習済みのモデルを読んだ手順を返す関数

    Parameters
    ----------
    recipe: dict
        当てはめたレシピ

    Returns
    ----------
    steps: list[dict]
        当てはめた状態 (state) に model を持つ手順 (手順の名前では選ばない.
        今は pretrained_tokenizer, pretrained_feature_extractor,
        pretrained_image_processor)
    """
    # 当てはめた状態にモデルの名前を残した手順 (足した入力データの手順も)
    steps = [
        step for part in (recipe, *(recipe.get("materials") or []))
        for step in part.get("item_steps") or []
        if isinstance(step, dict) and isinstance(step.get("state"), dict)
        and "model" in step["state"]
    ]

    return steps


def input_refs(value: Any) -> list[str]:
    """
    ノードの inputs から, 参照する入力かノードの名前を並べて返す関数

    Parameters
    ----------
    value: Any
        ノードの inputs (文字, 並び, ポートごとの辞書)

    Returns
    ----------
    names: list[str]
        参照する名前 (「名前:ポート」はポートを除く)
    """
    # 文字はそのまま, 並びと辞書は中を順に
    names: list[str] = []
    if isinstance(value, str):
        names.append(value.partition(":")[0])
    elif isinstance(value, (list, tuple)):
        for item in value:
            names.extend(input_refs(item))
    elif isinstance(value, dict):
        for item in value.values():
            names.extend(input_refs(item))

    return names


def model_nodes(spec: dict, records: Optional[list] = None) -> list[dict]:
    """
    モデルの入力を直に受け取る, 学習済みのモデルを読むノードを返す関数

    Parameters
    ----------
    spec: dict
        モデルの定義
    records: Optional[list] = None
        推論パッケージの model.pretrained の記録 (推論パッケージの定義は,
        写さない重みの revision を固定したものに替えてあるため, 記録に残る
        元の値で比べる)

    Returns
    ----------
    nodes: list[dict]
        定義の一番上のノードのうち, 部品の引数に model_name と revision の
        両方があるものの {node, model, revision, recorded, written}.
        recorded は記録の revision で比べたか, written は定義の revision
        (記録と食い違うときだけ. 食い違えば定義の値で比べる)
    """
    # 記録に残った revision と, 固定した revision
    kept = {
        str(record.get("node")): record for record in records or []
        if isinstance(record, dict) and record.get("revision") is not None
    }
    inputs = set(spec.get("inputs") or {})
    nodes = []
    for node, item in (spec.get("nodes") or {}).items():
        if not isinstance(item, dict) or not inputs & set(
            input_refs(item.get("inputs"))
        ):
            continue
        try:
            defaults = {
                param.name: param.default
                for param in get_unit(str(item.get("unit"))).params
            }
        except KeyError:
            continue
        if not {"model_name", "revision"} <= set(defaults):
            continue
        params = item.get("params") or {}
        written = params.get("revision", defaults["revision"])
        record = kept.get(str(node))
        recorded = record["revision"] if record is not None and written in (
            record["revision"], record.get("pinned_revision")
        ) else None
        nodes.append({
            "node": str(node), "model": params.get("model_name"),
            "revision": written if recorded is None else recorded,
            "recorded": recorded is not None,
            "written": written if record is not None and recorded is None
            else None,
            "record": record,
        })

    return nodes


def is_hash(revision: Any) -> bool:
    """
    revision がコミットのハッシュかを返す関数

    Parameters
    ----------
    revision: Any
        revision の値

    Returns
    ----------
    pinned: bool
        40 文字の 16 進数なら True (ブランチの名前, None, 他は False)
    """
    # 小文字の 16 進数の 40 文字だけ
    pinned = isinstance(revision, str) and bool(
        HASH_PATTERN.fullmatch(revision)
    )

    return pinned


def is_local(model: Any) -> bool:
    """
    学習済みのモデルの名前が, 手元のディレクトリを指すかを返す関数

    Parameters
    ----------
    model: Any
        モデルの名前 (Hugging Face の名前かディレクトリ)

    Returns
    ----------
    local: bool
        今あるディレクトリか, 絶対パス, ./ や ../ や ~ で始まるパスなら
        True (推論する環境にディレクトリが無い場合も, パスの形で分かる)
    """
    # パスの形と, 今あるディレクトリ
    local = isinstance(model, str) and (
        model.startswith(("./", "../", "~"))
        or Path(model).is_absolute()
        or os.path.isdir(model)
    )

    return local


def revision_text(revision: Any) -> str:
    """
    revision を文に出す形にする関数

    Parameters
    ----------
    revision: Any
        revision の値

    Returns
    ----------
    text: str
        None は「指定なし」, 他は値の文字
    """
    # 書いていないリビジョンの言い方
    text = "指定なし" if revision is None else str(revision)

    return text


def revision_mismatch(node: dict, op: Any, revision: Any) -> str:
    """
    ノードと前処理の手順で revision が違うことを伝える文を返す関数

    Parameters
    ----------
    node: dict
        model_nodes の返すノード
    op: Any
        前処理の手順の名前
    revision: Any
        前処理の手順の revision

    Returns
    ----------
    text: str
        何と何が違ったかの文 (記録の値で比べたときは, 推論パッケージを作った
        ときの定義の値だと書く. 今の定義は固定したものに替わっているため)
    """
    # 記録の値か, 今の定義の値か
    value = revision_text(node["revision"])
    head = (
        f"推論パッケージを作ったときの定義では、ノード {node['node']} の "
        f"revision は {value} でした。これは"
        if node["recorded"] else
        f"ノード {node['node']} の revision {value} は、"
    )
    text = (
        f"{head}前処理の手順 {op} の revision {revision} と違います。"
        "同じモデルでもリビジョンが違うと、前処理と重みが合いません。"
    )

    return text


def compare_sources(
    spec: dict, recipe: dict, records: Optional[list] = None,
    reading: bool = False
) -> list[str]:
    """
    学習済みのモデルを読むノードの名前とリビジョンを, 前処理の手順と比べる関数

    Parameters
    ----------
    spec: dict
        モデルの定義
    recipe: dict
        当てはめたレシピ
    records: Optional[list] = None
        推論パッケージの model.pretrained の記録 (作るときは None)
    reading: bool = False
        推論パッケージを読むときか (止めるときの案内を, 定義を直すことでは
        なく, 学習し直して作り直すことにする. 重みはもう合わないため)

    Returns
    ----------
    messages: list[str]
        リビジョンを確かめられない組と, 記録と定義の revision が食い違う
        ノードの警告の文 (無ければ空)

    Raises
    ----------
    ValueError
        名前が違う組と, リビジョンがどちらもハッシュで違う組がある場合
    """
    # 前処理の手順とノードの全ての組
    messages: list[str] = []
    nodes = model_nodes(spec, records)
    rebuild = (
        "推論パッケージを作った後に定義かレシピを書き換えると、重みと前処理"
        "が合わなくなります。学習し直して、推論パッケージを作り直して"
        "ください。"
    )
    for node in nodes:
        if node["written"] is not None:
            record = node["record"]
            messages.append(
                f"ノード {node['node']} の revision が、定義では "
                f"{revision_text(node['written'])}、推論パッケージを作った"
                f"ときの記録では {revision_text(record['revision'])} (固定"
                f"したもの {revision_text(record.get('pinned_revision'))}) "
                "で、食い違っています。作った後に定義を書き換えた可能性が"
                "あります。前処理との比べは定義の値で行いました。"
            )
    for step in model_steps(recipe):
        op = step.get("op")
        model = step["state"].get("model")
        revision = step["state"].get("revision")
        for node in nodes:
            if node["model"] != model:
                raise ValueError(
                    f"ノード {node['node']} が読む学習済みのモデル "
                    f"{node['model']} は、前処理の手順 {op} が使うモデル "
                    f"{model} と違います。" + (rebuild if reading else (
                        "前処理と重みでモデルが違うと、エラーにならずに予測"
                        "だけが悪くなります。ノードの model_name を "
                        f"{model} にしてください。"
                    ))
                )
            if is_hash(node["revision"]) and is_hash(revision):
                if node["revision"] != revision:
                    raise ValueError(
                        revision_mismatch(node, op, revision)
                        + (rebuild if reading else (
                            f"ノードの revision を {revision} にして"
                            "ください。"
                        ))
                    )
                continue
            if is_local(model):
                messages.append(
                    f"ノード {node['node']} と前処理の手順 {op} は、手元の"
                    f"ディレクトリ {model} から読んだので、学習と推論で同じ"
                    "ファイルかは確かめられません。ディレクトリの中身を"
                    "変えないでください。"
                )
                continue
            messages.append(
                f"ノード {node['node']} の revision "
                f"({revision_text(node['revision'])}) と、前処理の手順 {op} "
                f"の revision ({revision_text(revision)}) "
                "が同じリビジョンかを確かめられません。どちらかがコミットの"
                "ハッシュでないためです。配布元がモデルを更新すると、学習と"
                "推論で中身が変わることがあります。revision をコミットの"
                "ハッシュに固定してください。"
            )

    return messages


def installed_transformers() -> Optional[str]:
    """
    今の環境に入っている transformers のバージョンを返す関数

    Parameters
    ----------
    None

    Returns
    ----------
    version: Optional[str]
        バージョン (入っていなければ None. 読み込まずに調べる)
    """
    # パッケージの情報だけを読む (transformers の読み込みは重いため)
    try:
        version: Optional[str] = metadata.version("transformers")
    except metadata.PackageNotFoundError:
        version = None

    return version


def version_messages(recipe: dict) -> list[str]:
    """
    前処理の手順を当てはめたときの transformers のバージョンを, 今の環境と
    比べる関数

    Parameters
    ----------
    recipe: dict
        当てはめたレシピ

    Returns
    ----------
    messages: list[str]
        バージョンが違う手順の警告の文 (無ければ空)

    Raises
    ----------
    ValueError
        学習済みのモデルの手順があり, 今の環境に transformers が無い場合
    """
    # 学習済みのモデルの手順は transformers が無ければかけられない
    steps = model_steps(recipe)
    current = installed_transformers()
    messages: list[str] = []
    if steps and current is None:
        raise ValueError(
            f"この推論パッケージは前処理の手順 {steps[0].get('op')} で学習済みの"
            "モデルを使うので、推論には transformers が必要です。"
            f"{PRETRAINED_INSTALL} で入れてください。"
        )
    for step in steps:
        fitted = step["state"].get("transformers")
        if fitted is None or str(fitted) == current:
            continue
        messages.append(
            f"前処理の手順 {step.get('op')} を当てはめたときの transformers "
            f"はバージョン {fitted} で、今の環境は {current} です。多くは同じ"
            "結果になりますが、予測が学習のときと変わることがあります。"
        )

    return messages


def source_warnings(
    spec: dict, recipe: dict, records: Optional[list], notes: list
) -> list[str]:
    """
    推論パッケージを読むときに, 前処理と重みのモデルを比べ, 警告を返す
    関数

    Parameters
    ----------
    spec: dict
        推論パッケージのモデルの定義
    recipe: dict
        推論パッケージにコピーしたレシピ
    records: Optional[list]
        model.pretrained の記録
    notes: list
        推論パッケージの注意 (作るときに書いた警告は出し直さない)

    Returns
    ----------
    messages: list[str]
        説明の pretrained_warnings に出す警告の文

    Raises
    ----------
    ValueError
        名前かリビジョンが違う組がある場合と, 学習済みのモデルの手順があるのに
        transformers が無い場合
    """
    # transformers の有無を先に. リビジョンを確かめられない組 (作るときに
    # 書いたものを除く) と transformers のバージョン
    versions = version_messages(recipe)
    messages = [
        message for message in compare_sources(
            spec, recipe, records, reading=True
        )
        if message not in notes
    ] + versions
    for message in messages:
        warnings.warn(message)

    return messages

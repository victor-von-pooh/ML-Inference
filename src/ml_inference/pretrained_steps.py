import re
import warnings
from importlib import metadata
from typing import Any, Optional

from ml_modelcontrol import get_unit

# コミットのハッシュ (Hugging Face の revision を固定した値)
HASH_PATTERN = re.compile(r"[0-9a-f]{40}")


def model_steps(recipe: dict) -> list[dict]:
    """
    レシピの 1 件ごとの前処理のうち, 既製のモデルを読んだ手順を返す関数

    Parameters
    ----------
    recipe: dict
        当てはめたレシピ

    Returns
    ----------
    steps: list[dict]
        当てはめた状態 (state) に model を持つ手順 (手順の名前では選ばない.
        今は pretrained_tokenizer と pretrained_feature_extractor)
    """
    # 当てはめた状態にモデルの名前を残した手順
    steps = [
        step for step in recipe.get("item_steps") or []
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
    モデルの入力を直に受け取る, 既製のモデルを読むノードを返す関数

    Parameters
    ----------
    spec: dict
        モデルの定義
    records: Optional[list] = None
        推論パッケージの model.pretrained の記録 (記録の revision は定義に
        書いてあった値. 推論パッケージの定義は固定したバージョンに替えてあるため)

    Returns
    ----------
    nodes: list[dict]
        定義の一番上のノードのうち, 部品の引数に model_name と revision の
        両方があるものの {node, model, revision}
    """
    # 定義に書いてあった revision (記録があればそちらを使う)
    written = {
        str(record.get("node")): record["revision"]
        for record in records or []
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
        revision = written[node] if node in written else params.get(
            "revision", defaults["revision"]
        )
        nodes.append({
            "node": str(node), "model": params.get("model_name"),
            "revision": revision,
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
    # 書いていないバージョンの言い方
    text = "指定なし" if revision is None else str(revision)

    return text


def compare_sources(
    spec: dict, recipe: dict, records: Optional[list] = None
) -> list[str]:
    """
    既製のモデルを読むノードの名前とバージョンを, 前処理の手順と比べる関数

    Parameters
    ----------
    spec: dict
        モデルの定義
    recipe: dict
        当てはめたレシピ
    records: Optional[list] = None
        推論パッケージの model.pretrained の記録 (作るときは None)

    Returns
    ----------
    messages: list[str]
        バージョンを確かめられない組の警告の文 (無ければ空)

    Raises
    ----------
    ValueError
        名前が違う組と, バージョンがどちらもハッシュで違う組がある場合
    """
    # 前処理の手順とノードの全ての組
    messages: list[str] = []
    for step in model_steps(recipe):
        op = step.get("op")
        model = step["state"].get("model")
        revision = step["state"].get("revision")
        for node in model_nodes(spec, records):
            if node["model"] != model:
                raise ValueError(
                    f"ノード {node['node']} が読む既製のモデル "
                    f"{node['model']} は、前処理の手順 {op} が使うモデル "
                    f"{model} と違います。前処理と重みでモデルが違うと、"
                    "エラーにならずに予測だけが悪くなります。ノードの "
                    f"model_name を {model} にしてください。"
                )
            if is_hash(node["revision"]) and is_hash(revision):
                if node["revision"] != revision:
                    raise ValueError(
                        f"ノード {node['node']} の revision "
                        f"{node['revision']} は、前処理の手順 {op} の "
                        f"revision {revision} と違います。同じモデルでもバージョンが"
                        "違うと前処理と重みが合わないので、ノードの revision "
                        f"を {revision} にしてください。"
                    )
                continue
            messages.append(
                f"ノード {node['node']} の revision "
                f"({revision_text(node['revision'])}) と、前処理の手順 {op} "
                f"の revision ({revision_text(revision)}) が同じバージョンかを確かめ"
                "られません。どちらかがコミットのハッシュでないためです。"
                "配布元がモデルを更新すると、学習と推論で中身が変わることが"
                "あります。revision をコミットのハッシュに固定してください。"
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
        バージョンが違う手順の警告の文 (無ければ空. 今の環境に
        transformers が無ければ比べない)
    """
    # 当てはめたときのバージョンを残した手順だけ
    current = installed_transformers()
    messages: list[str] = []
    if current is None:
        return messages
    for step in model_steps(recipe):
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
        名前かバージョンが違う組がある場合
    """
    # バージョンを確かめられない組 (作るときに書いたものを除く) と transformers
    messages = [
        message for message in compare_sources(spec, recipe, records)
        if message not in notes
    ] + version_messages(recipe)
    for message in messages:
        warnings.warn(message)

    return messages

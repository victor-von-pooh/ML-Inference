import importlib.util
import os
from pathlib import Path
import sys
import textwrap
import time
import wave

import numpy as np
import pytest
import torch
import yaml

import ml_inference
from ml_inference import (
    BUNDLE_FORMAT_VERSION, RESULT_FORMAT_VERSION, ScriptFailedError,
    ScriptNotApprovedError, load_bundle, load_script_bundle,
    make_script_bundle, read_result, read_script_result, run_script_bundle,
    script_fingerprint, write_script_result
)
from ml_inference.script import (
    SCRIPT_BUNDLE_VERSION, SCRIPT_RESULT_VERSION, file_sha256
)

# 子のプロセスが, このテストと同じ ml_inference を読むための場所
# (入口を動かすプロセスには呼ぶ側の PYTHONPATH を渡さないので, 足して渡す)
SOURCE_ROOT = str(Path(ml_inference.__file__).resolve().parents[1])
CHILD_ENV = {"PYTHONPATH": SOURCE_ROOT}

# 曲の埋め込みの課題の入口の例 (wav を直に読み, スクリプトの中の nn.Module
# で切り出しを埋め込み, 平均して 1 曲の埋め込みにする)
MODEL_PY = '''
import wave

import numpy as np
import torch
from torch import nn

N_FFT = 128
HOP = 64
N_BANDS = 8
DIM = 4
CROP_SECONDS = 0.25


def read_wav(path):
    with wave.open(str(path)) as w:
        rate = w.getframerate()
        raw = w.readframes(w.getnframes())
        channels = w.getnchannels()
    x = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    return x.reshape(-1, channels).mean(axis=1), rate


class Encoder(nn.Module):
    def __init__(self):
        super(Encoder, self).__init__()
        self.net = nn.Sequential(
            nn.Conv1d(N_BANDS, 8, 3, padding=1), nn.ReLU()
        )
        self.head = nn.Linear(8, DIM)

    def forward(self, x):
        s = torch.stft(x, N_FFT, HOP, window=torch.hann_window(N_FFT),
                       return_complex=True).abs()
        s = s[:, : (s.shape[1] // N_BANDS) * N_BANDS]
        s = s.reshape(s.shape[0], N_BANDS, -1, s.shape[-1]).mean(dim=2)
        h = self.net(torch.log1p(s * 10)).mean(dim=-1)
        z = self.head(h)
        return z / z.norm(dim=-1, keepdim=True).clamp_min(1e-12)
'''

PREDICT_PY = '''
import torch

from ml_inference.script import write_script_result
from model import CROP_SECONDS, Encoder, read_wav


def predict(bundle, source, output):
    model = Encoder()
    model.load_state_dict(
        torch.load(bundle / "weights" / "encoder.pt", weights_only=True)
    )
    model.eval()
    files = sorted(source.glob("*.wav")) if source.is_dir() else [source]
    rows = []
    for f in files:
        wav, rate = read_wav(f)
        crop = int(CROP_SECONDS * rate)
        if len(wav) < crop:
            rows.append({"item": f.name, "reason": "曲が短すぎます。"})
            continue
        pieces = torch.stack([
            torch.from_numpy(wav[s:s + crop].copy())
            for s in range(0, len(wav) - crop + 1, crop)
        ])
        with torch.no_grad():
            e = model(pieces).mean(dim=0)
        e = e / e.norm()
        rows.append({
            "item": f.name, "group": f.stem.split("_", 1)[1],
            "output": e.numpy(), "seconds": len(wav) / rate,
        })
    write_script_result(bundle, output, rows, source=source.name)
'''

# 安全の手当てを確かめる入口 (環境変数, 起こしたプロセス, エラー)
CHECKS_PY = '''
import os
from pathlib import Path
import subprocess
import time

from ml_inference.script import write_script_result


def marker(bundle, source, output):
    Path(os.environ["MARKER"]).write_text("ran")
    write_script_result(bundle, output, [{"item": "a", "output": [1.0]}])


def environment(bundle, source, output):
    seen = {
        name: os.environ.get(name, "")
        for name in ("ML_STUDIO_TOKEN", "ML_PROVIDE_TOKEN", "VIRTUAL_ENV")
    }
    rows = [{"item": k, "reason": f"{k}={v}"} for k, v in seen.items()]
    write_script_result(bundle, output, rows)


def spawn(bundle, source, output):
    child = subprocess.Popen(["sleep", "60"])
    Path(os.environ["PID_FILE"]).write_text(str(child.pid))
    write_script_result(bundle, output, [{"item": "a", "output": [1.0]}])


def hang(bundle, source, output):
    child = subprocess.Popen(["sleep", "60"])
    Path(os.environ["PID_FILE"]).write_text(str(child.pid))
    time.sleep(60)


def fail(bundle, source, output):
    raise RuntimeError("入口の中で壊れました")
'''


def write_wav(path: Path, frequency: float, seconds: float) -> None:
    """
    正弦波の wav を書く関数

    Parameters
    ----------
    path: Path
        書く場所
    frequency: float
        周波数 (Hz)
    seconds: float
        長さ (秒)

    Returns
    ----------
    None
    """
    # 8000 Hz の 1 チャンネルの 16 ビット
    rate = 8000
    t = np.arange(int(rate * seconds)) / rate
    data = (np.sin(2 * np.pi * frequency * t) * 12000).astype(np.int16)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(data.tobytes())


@pytest.fixture
def song_project(tmp_path: Path) -> dict:
    """
    曲の埋め込みの学習のプロジェクト, 重み, 推論する wav を作る関数

    Parameters
    ----------
    tmp_path: Path
        一時のディレクトリ

    Returns
    ----------
    paths: dict
        project, weights, songs (wav のフォルダ)
    """
    # 学習のプロジェクトの入口とモデルのモジュール
    project = tmp_path / "project"
    project.mkdir()
    (project / "model.py").write_text(MODEL_PY, encoding="utf-8")
    (project / "predict.py").write_text(PREDICT_PY, encoding="utf-8")

    # 学習した重みの代わり (モデルのモジュールで作った初めの重み)
    spec = importlib.util.spec_from_file_location(
        "song_model", project / "model.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    torch.manual_seed(0)
    run = tmp_path / "run"
    run.mkdir()
    weights = run / "encoder.pt"
    torch.save(module.Encoder().state_dict(), weights)

    # 2 人のアーティストの 2 曲ずつと, 短すぎる 1 曲
    songs = tmp_path / "songs"
    songs.mkdir()
    for i, (name, frequency) in enumerate([
        ("a_ann", 220.0), ("b_ann", 330.0), ("c_bob", 1200.0),
        ("d_bob", 1500.0)
    ]):
        write_wav(songs / f"{name}.wav", frequency, 1.0)
    write_wav(songs / "e_cat.wav", 440.0, 0.1)
    paths = {"project": project, "weights": weights, "songs": songs,
             "run": run}

    return paths


def make_song_bundle(paths: dict, where: Path) -> ml_inference.ScriptBundle:
    """
    曲の埋め込みの推論パッケージを作る関数

    Parameters
    ----------
    paths: dict
        song_project の結果
    where: Path
        推論パッケージのディレクトリ

    Returns
    ----------
    bundle: ScriptBundle
        作った推論パッケージ
    """
    # 入口とモデルのモジュールと重み
    bundle = make_script_bundle(
        where, paths["project"], "predict.py",
        files=["predict.py", "model.py"], weights=[paths["weights"]],
        form="vector", input_kind="wav のフォルダ",
        measures={"seconds": {"label": "曲の長さ", "unit": "秒"}},
        run=paths["run"]
    )

    return bundle


def make_checks_bundle(tmp_path: Path, function: str) -> Path:
    """
    安全の手当てを確かめる入口の推論パッケージを作る関数

    Parameters
    ----------
    tmp_path: Path
        一時のディレクトリ
    function: str
        入口の関数の名前

    Returns
    ----------
    where: Path
        推論パッケージのディレクトリ
    """
    # 入口のファイルと, 中身の無い重み
    project = tmp_path / f"checks_{function}"
    project.mkdir()
    (project / "checks.py").write_text(CHECKS_PY, encoding="utf-8")
    (project / "w.bin").write_bytes(b"0")
    where = tmp_path / f"bundle_{function}"
    make_script_bundle(
        where, project, "checks.py", files=["checks.py"],
        weights=[project / "w.bin"], form="vector", input_kind="何でも",
        function=function
    )

    return where


def test_versions() -> None:
    # 推論パッケージと結果の形のバージョンを上げた
    assert BUNDLE_FORMAT_VERSION == SCRIPT_BUNDLE_VERSION == 19
    assert RESULT_FORMAT_VERSION == SCRIPT_RESULT_VERSION == 6


def test_song_bundle_runs_entry_in_child(
    song_project: dict, tmp_path: Path
) -> None:
    # 推論パッケージに入口, モデルのモジュール, 重み, 数の説明を写す
    bundle = make_song_bundle(song_project, tmp_path / "bundle")
    info = yaml.safe_load(
        (bundle.path / "inference.yaml").read_text(encoding="utf-8")
    )
    assert info["format_version"] == 19
    assert info["script"]["entry"] == {
        "file": "code/predict.py", "function": "predict"
    }
    assert [r["path"] for r in info["script"]["files"]] == [
        "code/model.py", "code/predict.py"
    ]
    assert info["script"]["weights"][0]["path"] == "weights/encoder.pt"
    assert info["script"]["measures"]["seconds"]["unit"] == "秒"
    assert info["run"]["path"] == str(song_project["run"].resolve())
    assert info["notes"] == ["ライセンスの記録がありません。"]

    # 承知した値を渡して, 学習の環境の Python の別のプロセスで動かす
    approved = script_fingerprint(bundle)
    result = run_script_bundle(
        bundle, song_project["songs"], tmp_path / "out", sys.executable,
        approved=approved, env=CHILD_ENV
    )
    frame = result["frame"]
    assert result["format_version"] == 6
    assert result["form"] == "vector"
    assert result["summary"] == {"rows": 5, "predicted": 4, "skipped": 1}
    assert list(frame["item"]) == [
        "a_ann.wav", "b_ann.wav", "c_bob.wav", "d_bob.wav", "e_cat.wav"
    ]
    assert list(frame["group"][:4]) == ["ann", "ann", "bob", "bob"]
    assert list(frame["status"]) == ["ok"] * 4 + ["skipped"]
    assert frame["reason"].iloc[4] == "曲が短すぎます。"
    assert frame["artifact"].iloc[4] == ""
    assert frame["seconds"].iloc[0] == pytest.approx(1.0)

    # 出力の中身は 1 曲の長さ 1 の埋め込み
    root = Path(result["directory"])
    vector = np.load(root / frame["artifact"].iloc[0])
    assert vector.shape == (4,)
    assert np.linalg.norm(vector) == pytest.approx(1.0, abs=1e-5)

    # 一般の読み込みも同じ読み方をする
    again = read_result(root)
    assert list(again["frame"]["artifact"]) == list(frame["artifact"])


def test_not_approved_does_not_run(tmp_path: Path) -> None:
    # 承知の値が無いか違えば, 入口を動かさず書き出し先も作らない
    where = make_checks_bundle(tmp_path, "marker")
    marker = tmp_path / "marker.txt"
    env = {**CHILD_ENV, "MARKER": str(marker)}
    for approved in (None, "", "0" * 64):
        with pytest.raises(ScriptNotApprovedError, match="承知"):
            run_script_bundle(where, tmp_path, tmp_path / "out",
                              sys.executable, approved=approved, env=env)
    assert not marker.exists()
    assert not (tmp_path / "out").exists()

    # 承知の後に写したファイルが替われば聞き直す (読み込みでも止める)
    approved = script_fingerprint(where)
    code = where / "code" / "checks.py"
    code.write_text(code.read_text(encoding="utf-8") + "\n# 足した行\n",
                    encoding="utf-8")
    with pytest.raises(ValueError, match="作ったときと違います"):
        run_script_bundle(where, tmp_path, tmp_path / "out", sys.executable,
                          approved=approved, env=env)
    assert not marker.exists()


def test_fingerprint_changes_with_weights(tmp_path: Path) -> None:
    # 重みが記録と違えば読まない
    where = make_checks_bundle(tmp_path, "marker")
    before = script_fingerprint(where)
    (where / "weights" / "w.bin").write_bytes(b"1")
    with pytest.raises(ValueError, match="作ったときと違います"):
        script_fingerprint(where)

    # 記録も書き換えて読めるようにしても, 承知の値が替わるので動かさない
    file = where / "inference.yaml"
    info = yaml.safe_load(file.read_text(encoding="utf-8"))
    info["script"]["weights"][0]["sha256"] = file_sha256(
        where / "weights" / "w.bin"
    )
    file.write_text(yaml.safe_dump(info, allow_unicode=True),
                    encoding="utf-8")
    assert script_fingerprint(where) != before
    with pytest.raises(ScriptNotApprovedError):
        run_script_bundle(where, tmp_path, tmp_path / "out", sys.executable,
                          approved=before, env=CHILD_ENV)


def test_marker_runs_when_approved(tmp_path: Path) -> None:
    # 承知した値なら動く
    where = make_checks_bundle(tmp_path, "marker")
    marker = tmp_path / "marker.txt"
    result = run_script_bundle(
        where, tmp_path, tmp_path / "out", sys.executable,
        approved=script_fingerprint(where),
        env={**CHILD_ENV, "MARKER": str(marker)}
    )
    assert marker.read_text() == "ran"
    assert result["summary"]["predicted"] == 1


def test_child_does_not_get_tokens(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # ML_ で始まる各段階の環境変数と Python の設定は子に渡さない
    monkeypatch.setenv("ML_STUDIO_TOKEN", "secret-studio")
    monkeypatch.setenv("ML_PROVIDE_TOKEN", "secret-provide")
    monkeypatch.setenv("VIRTUAL_ENV", "/somewhere")
    where = make_checks_bundle(tmp_path, "environment")
    result = run_script_bundle(
        where, tmp_path, tmp_path / "out", sys.executable,
        approved=script_fingerprint(where), env=CHILD_ENV
    )
    assert list(result["frame"]["reason"]) == [
        "ML_STUDIO_TOKEN=", "ML_PROVIDE_TOKEN=", "VIRTUAL_ENV="
    ]


def alive(pid: int) -> bool:
    """
    プロセスが動いているかを返す関数

    Parameters
    ----------
    pid: int
        プロセスの ID

    Returns
    ----------
    running: bool
        動いていれば True (止めた後の, 親が回収していないプロセスは除く)
    """
    # シグナル 0 で存在を確かめ, 2 秒まで止まるのを待つ
    deadline = time.monotonic() + 2.0
    while time.monotonic() < deadline:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return False
        state = os.popen(f"ps -o stat= -p {pid}").read().strip()
        if not state or state.startswith("Z"):
            return False
        time.sleep(0.1)
    running = True

    return running


def test_group_is_stopped_after_entry_returns(tmp_path: Path) -> None:
    # 入口が起こして残したプロセスも, 終わった後にグループごと止める
    where = make_checks_bundle(tmp_path, "spawn")
    pid_file = tmp_path / "pid.txt"
    run_script_bundle(
        where, tmp_path, tmp_path / "out", sys.executable,
        approved=script_fingerprint(where),
        env={**CHILD_ENV, "PID_FILE": str(pid_file)}
    )
    assert not alive(int(pid_file.read_text()))


def test_timeout_stops_group(tmp_path: Path) -> None:
    # 時間の上限を超えたら, 入口と起こしたプロセスを止める
    where = make_checks_bundle(tmp_path, "hang")
    pid_file = tmp_path / "pid.txt"
    started = time.monotonic()
    with pytest.raises(TimeoutError, match="止めました"):
        run_script_bundle(
            where, tmp_path, tmp_path / "out", sys.executable,
            approved=script_fingerprint(where), timeout=3,
            env={**CHILD_ENV, "PID_FILE": str(pid_file)}
        )
    assert time.monotonic() - started < 30
    assert not alive(int(pid_file.read_text()))


def test_entry_error_returns_output(tmp_path: Path) -> None:
    # 入口のエラーは終了コードと出力の末尾を付けて返す
    where = make_checks_bundle(tmp_path, "fail")
    with pytest.raises(ScriptFailedError, match="入口の中で壊れました") as error:
        run_script_bundle(
            where, tmp_path, tmp_path / "out", sys.executable,
            approved=script_fingerprint(where), env=CHILD_ENV
        )
    assert error.value.returncode != 0


def test_make_rejects_files_outside_project(tmp_path: Path) -> None:
    # 写すファイルはプロジェクトの中の普通のファイルで, 入口を含む
    project = tmp_path / "project"
    project.mkdir()
    (project / "predict.py").write_text("def predict(*a):\n    pass\n")
    (tmp_path / "secret.py").write_text("x = 1\n")
    (project / "link.py").symlink_to(tmp_path / "secret.py")
    (project / "w.pt").write_bytes(b"0")
    common = {"weights": [project / "w.pt"], "form": "vector",
              "input_kind": "表"}
    with pytest.raises(ValueError, match="外"):
        make_script_bundle(tmp_path / "b1", project, "predict.py",
                           files=["predict.py", "../secret.py"], **common)
    with pytest.raises(ValueError, match="リンク"):
        make_script_bundle(tmp_path / "b2", project, "predict.py",
                           files=["predict.py", "link.py"], **common)
    with pytest.raises(ValueError, match="入口"):
        make_script_bundle(tmp_path / "b3", project, "predict.py",
                           files=[], **common)
    with pytest.raises(ValueError, match="出力の形"):
        make_script_bundle(tmp_path / "b4", project, "predict.py",
                           files=["predict.py"],
                           **{**common, "form": "unknown"})
    with pytest.raises(ValueError, match="数の列の名前"):
        make_script_bundle(tmp_path / "b5", project, "predict.py",
                           files=["predict.py"],
                           measures={"status": {}}, **common)


def test_load_bundle_points_to_script_kind(
    song_project: dict, tmp_path: Path
) -> None:
    # モデルを組み立てる読み込みは, この種類を読まずに理由を返す
    bundle = make_song_bundle(song_project, tmp_path / "bundle")
    with pytest.raises(ValueError, match="自分で書いた入口"):
        load_bundle(bundle.path)
    assert load_script_bundle(bundle.path).form == "vector"


@pytest.fixture
def written(tmp_path: Path) -> Path:
    """
    入口の書き出しの関数で書いた結果を作る関数

    Parameters
    ----------
    tmp_path: Path
        一時のディレクトリ

    Returns
    ----------
    out: Path
        結果のディレクトリ
    """
    # 配列の 1 件と, 課題で使う形式のファイルの 1 件
    where = make_checks_bundle(tmp_path, "marker")
    shape = tmp_path / "shape.ply"
    shape.write_text("ply\n")
    out = tmp_path / "result"
    write_script_result(where, out, [
        {"item": "a", "output": np.ones(3)},
        {"item": "b", "output": shape},
    ])

    return out


def test_write_keeps_file_formats(written: Path) -> None:
    # 配列は .npy に, ファイルは拡張子のまま artifacts/ に置く
    result = read_script_result(written)
    assert list(result["frame"]["artifact"]) == [
        "artifacts/000000.npy", "artifacts/000001.ply"
    ]
    assert result["artifacts"]["formats"] == ["npy", "ply"]


def test_read_refuses_links(written: Path, tmp_path: Path) -> None:
    # 出力の中身のリンクを辿らない
    outside = tmp_path / "outside.npy"
    np.save(outside, np.zeros(2))
    target = written / "artifacts" / "000000.npy"
    target.unlink()
    target.symlink_to(outside)
    with pytest.raises(ValueError, match="リンク"):
        read_script_result(written)


def test_read_refuses_linked_table(written: Path, tmp_path: Path) -> None:
    # 表のリンクも辿らない
    outside = tmp_path / "outside.csv"
    (written / "predictions.csv").rename(outside)
    (written / "predictions.csv").symlink_to(outside)
    with pytest.raises(ValueError, match="リンク"):
        read_script_result(written)


def test_read_refuses_paths_outside(written: Path) -> None:
    # artifact の列は artifacts/ の中の, 自分の行の位置の名前だけを指せる
    table = written / "predictions.csv"
    text = table.read_text(encoding="utf-8-sig")
    table.write_text(
        text.replace("artifacts/000000.npy", "../../etc/passwd"),
        encoding="utf-8-sig"
    )
    with pytest.raises(ValueError, match="使えない場所"):
        read_script_result(written)
    table.write_text(
        text.replace("artifacts/000000.npy", "artifacts/000001.ply"),
        encoding="utf-8-sig"
    )
    with pytest.raises(ValueError, match="使えない場所"):
        read_script_result(written)


def test_read_limits_size(written: Path) -> None:
    # 表と出力の中身の大きさに上限を置く
    with pytest.raises(ValueError, match="大きすぎます"):
        read_script_result(written, max_table_bytes=10)
    with pytest.raises(ValueError, match="大きすぎます"):
        read_script_result(written, max_artifact_bytes=10)


def test_read_refuses_unknown_columns(written: Path) -> None:
    # 説明の無い列と, 決まりの外の状態は読まない
    table = written / "predictions.csv"
    text = table.read_text(encoding="utf-8-sig")
    table.write_text(text.replace("artifact\n", "artifact,extra\n", 1),
                     encoding="utf-8-sig")
    with pytest.raises(ValueError, match="列が違います"):
        read_script_result(written)
    table.write_text(text.replace(",ok,", ",done,", 1),
                     encoding="utf-8-sig")
    with pytest.raises(ValueError, match="status"):
        read_script_result(written)


def test_write_refuses_unknown_measure(tmp_path: Path) -> None:
    # 推論パッケージに説明の無い数は書かない
    where = make_checks_bundle(tmp_path, "marker")
    with pytest.raises(ValueError, match="知らない項目"):
        write_script_result(where, tmp_path / "out",
                            [{"item": "a", "score": 1.0}])


def test_runner_is_plain_python() -> None:
    # 子のプロセスで読むコードは, このライブラリを読まない
    from ml_inference.script import RUNNER

    assert "ml_inference" not in RUNNER
    assert textwrap.dedent(RUNNER).strip().startswith("import importlib")

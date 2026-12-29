"""Phase 2's offline grader (``offline.py``, CLI ``grade-offline``)."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pytest

from market_maker import main
from market_maker.offline import check_offline_bands, grade_offline
from tests.test_score import pin

OUT = {
    "train_rows": 10,
    "test_windows": 5,
    "horizons": {
        "10s": {"seq_r2": 0.01, "ridge_r2": 0.02, "seq_minus_ridge_r2": -0.01, "seq_r2_ci95": [0.0, 0.02]},
        "60s": {"seq_r2": float("nan"), "ridge_r2": None, "flag": True},
    },
}


def claim(cid: str, path: str, lo: float | None = None, hi: float | None = None, **kw: Any) -> dict[str, Any]:
    c: dict[str, Any] = {"id": cid, "source": kw.pop("source", "seq-btcusd"), "path": path, **kw}
    if lo is not None:
        c["lo"] = lo
    if hi is not None:
        c["hi"] = hi
    return c


def test_each_claim_is_graded_with_inclusive_bounds_and_missing_values_are_no_data() -> None:
    bands = {
        "version": "t",
        "claims": [
            claim("in", "horizons/10s/seq_r2", 0.0, 0.02),
            claim("at-lo", "horizons/10s/seq_r2", 0.01, 0.5),
            claim("at-hi", "horizons/10s/ridge_r2", -1.0, 0.02),
            claim("below", "horizons/10s/seq_minus_ridge_r2", -0.005, 0.0),
            claim("above", "horizons/10s/ridge_r2", None, 0.019),
            claim("lo-only", "horizons/10s/ridge_r2", 0.019),
            claim("hi-only-fail", "horizons/10s/seq_r2", None, 0.0),
            claim("nan", "horizons/60s/seq_r2", -1.0, 1.0),
            claim("null", "horizons/60s/ridge_r2", -1.0, 1.0),
            claim("no-path", "horizons/1s/seq_r2", -1.0, 1.0),
            claim("no-source", "horizons/10s/seq_r2", -1.0, 1.0, source="seq-ethusd"),
            claim("top", "train_rows", 10, 10),
        ],
    }
    g = grade_offline({"seq-btcusd": OUT}, bands)
    res = {r["id"]: r["result"] for r in g["claims"]}
    assert res == {
        "in": "pass",
        "at-lo": "pass",
        "at-hi": "pass",
        "below": "fail",
        "above": "fail",
        "lo-only": "pass",
        "hi-only-fail": "fail",
        "nan": "no_data",
        "null": "no_data",
        "no-path": "no_data",
        "no-source": "no_data",
        "top": "pass",
    }
    assert (g["passed"], g["failed"], g["no_data"], g["total"]) == (5, 3, 4, 12)
    first = g["claims"][0]
    assert first == {
        "id": "in",
        "source": "seq-btcusd",
        "path": "horizons/10s/seq_r2",
        "value": 0.01,
        "lo": 0.0,
        "hi": 0.02,
        "result": "pass",
    }
    assert g["claims"][7]["value"] is None and math.isnan(OUT["horizons"]["60s"]["seq_r2"])


@pytest.mark.parametrize(
    "bad, msg",
    [
        ({"claims": []}, "no claims"),
        ({}, "no claims"),
        ({"claims": [{"source": "s", "path": "p", "lo": 0}]}, "without an id"),
        ({"claims": [claim("a", "p", 0), claim("a", "q", 0)]}, "used twice"),
        ({"claims": [claim("a", "p", 0, metric="x")]}, "unknown keys"),
        ({"claims": [claim("a", "p", 0, hl=1)]}, "unknown keys"),
        ({"claims": [{"id": "a", "path": "p", "lo": 0}]}, "missing ['source']"),
        ({"claims": [{"id": "a", "source": "s", "lo": 0}]}, "missing ['path']"),
        ({"claims": [{"id": "a", "source": "s", "path": "", "lo": 0}]}, "missing ['path']"),
        ({"claims": [claim("a", "p")]}, "no bound"),
        ({"claims": [claim("a", "p", True)]}, "not a number"),
        ({"claims": [claim("a", "p", "0")]}, "not a number"),
        ({"claims": [claim("a", "p", None, False)]}, "not a number"),
        ({"claims": [claim("a", "p", 1, 0)]}, "lo is above hi"),
    ],
)
def test_a_malformed_bands_file_is_refused(bad: dict[str, Any], msg: str) -> None:
    with pytest.raises(ValueError, match=msg.replace("[", r"\[").replace("]", r"\]")):
        check_offline_bands(bad)
    with pytest.raises(ValueError):
        grade_offline({"seq-btcusd": OUT}, bad)


@pytest.mark.parametrize("path", ["horizons/10s", "horizons/10s/seq_r2_ci95", "horizons/60s/flag"])
def test_a_path_that_ends_on_a_block_or_a_flag_is_an_error(path: str) -> None:
    with pytest.raises(ValueError, match="is not a number"):
        grade_offline({"seq-btcusd": OUT}, {"claims": [claim("a", path, -1, 1)]})


def test_cli_grades_a_pinned_bands_file_and_refuses_anything_else(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    src = tmp_path / "eval.json"
    src.write_text(json.dumps(OUT))
    d = tmp_path / "prereg"
    d.mkdir()
    bands = d / "b.json"
    bands.write_text(json.dumps({"version": "v1", "claims": [claim("a", "horizons/10s/seq_r2", 0.0, 0.02)]}))
    out = tmp_path / "g.json"

    def run(*extra: str, b: Path = bands) -> int:
        return main(["grade-offline", *extra, "--bands", str(b), "--out", str(out)])

    assert run(f"seq-btcusd={src}") == 2  # not pinned
    assert "refused to grade" in capsys.readouterr().err and not out.exists()
    pin(bands)
    assert run(f"seq-btcusd={src}") == 0
    g = json.loads(out.read_text())
    assert g["grade"]["passed"] == 1 and g["grade"]["bands"]["pinned"] == "prereg/b.json"
    assert g["grade"]["bands"]["version"] == "v1" and g["grade"]["bands"]["file"] == "b.json"
    assert g["inputs"] == [
        {
            "name": "seq-btcusd",
            "file": "eval.json",
            "bytes": src.stat().st_size,
            "sha256": g["inputs"][0]["sha256"],
        }
    ]
    assert len(g["inputs"][0]["sha256"]) == 64
    assert json.loads(capsys.readouterr().out) == g
    out.unlink()
    for bad in ([f"seq-btcusd={src}", f"seq-btcusd={src}"], [f"={src}"], ["seq-btcusd="], ["seq-btcusd"]):
        assert run(*bad) == 2 and not out.exists(), bad
    assert run(f"seq-btcusd={tmp_path / 'missing.json'}") == 2
    # a widened band after the pin is refused; --draft-bands grades it and says it is unpinned
    bands.write_text(json.dumps({"version": "v1", "claims": [claim("a", "horizons/10s/seq_r2", -1.0, 1.0)]}))
    assert run(f"seq-btcusd={src}") == 2 and not out.exists()
    assert run("--draft-bands", f"seq-btcusd={src}") == 0
    assert json.loads(out.read_text())["grade"]["bands"]["pinned"] is None
    capsys.readouterr()


def feature_file(ts: list[int], seg: list[int], cfg: str = '{"sample_us": 200000}') -> dict[str, Any]:
    import numpy as np

    n = len(ts)
    return {
        "x": np.arange(n * 2, dtype=float).reshape(n, 2) + ts[0] if n else np.zeros((0, 2)),
        "y": np.arange(n * 3, dtype=float).reshape(n, 3) - ts[0] if n else np.zeros((0, 3)),
        "ts": np.array(ts, dtype=np.int64),
        "seg": np.array(seg, dtype=np.int64),
        "x_names": np.array(["a", "b"]),
        "y_names": np.array(["h1", "h2", "h3"]),
        "cfg": np.array(cfg),
    }


def test_select_rows_keeps_rows_in_its_ranges_and_joins_files_apart() -> None:
    import numpy as np

    from market_maker.offline import select_rows

    a = feature_file([10, 20, 30, 40, 50], [0, 0, 1, 1, 1])
    b = feature_file([100, 110, 120, 130], [0, 0, 0, 2])
    out = select_rows([a, b], [(20, 40), (110, 131)])
    assert out["ts"].tolist() == [20, 30, 110, 120, 130]
    # each kept row keeps its own features and labels
    assert np.array_equal(out["x"], np.concatenate([a["x"][1:3], b["x"][1:4]]))
    assert np.array_equal(out["y"], np.concatenate([a["y"][1:3], b["y"][1:4]]))
    # the second file's segments are moved past the first file's (max 1, so +2)
    assert out["seg"].tolist() == [0, 1, 2, 2, 4]
    assert all(np.array_equal(out[k], a[k]) for k in ("x_names", "y_names", "cfg"))
    # offsets add up over files: a third file's segments come after the second's
    c = feature_file([200, 210], [0, 1])
    assert select_rows([a, b, c], [(0, 999)])["seg"].tolist() == [0, 0, 1, 1, 1, 2, 2, 2, 4, 5, 6]
    # range ends are exclusive, starts inclusive; a single file keeps everything in range
    assert select_rows([a], [(10, 50)])["ts"].tolist() == [10, 20, 30, 40]
    assert select_rows([a], [(0, 10)])["ts"].tolist() == []
    # refusals
    for files, ranges, msg in [
        ([], [(0, 1)], "no input"),
        ([a], [], "from < until"),
        ([a], [(5, 5)], "from < until"),
        ([a, feature_file([60], [0], cfg='{"sample_us": 100000}')], [(0, 99)], "other features"),
        ([b, a], [(0, 999)], "out of time order"),
        ([a, a], [(0, 999)], "out of time order"),
        ([a, feature_file([50, 60], [0, 0])], [(0, 999)], "out of time order"),  # 50 twice
        ([feature_file([30, 20], [0, 0])], [(0, 99)], "out of time order"),
        ([{k: v for k, v in a.items() if k != "seg"}], [(0, 99)], "has no"),
    ]:
        with pytest.raises(ValueError, match=msg):
            select_rows(files, ranges)
    x_other = dict(a, x_names=np.array(["a", "c"]))
    with pytest.raises(ValueError, match="other features"):
        select_rows([a, dict(x_other, ts=a["ts"] + 1000)], [(0, 9999)])


def test_select_rows_cli_writes_the_kept_rows(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    import numpy as np

    a, b = tmp_path / "a.npz", tmp_path / "b.npz"
    np.savez_compressed(a, **feature_file([10, 20, 30], [0, 0, 0]))
    np.savez_compressed(b, **feature_file([100, 110], [0, 0]))
    out = tmp_path / "o.npz"
    argv = ["select-rows", str(out), str(a), str(b), "--keep-us", "20", "31", "--keep-us", "100", "101"]
    assert main(argv) == 0
    d = np.load(out)
    assert d["ts"].tolist() == [20, 30, 100] and d["seg"].tolist() == [0, 0, 1]
    assert json.loads(capsys.readouterr().out)["rows"] == 3


def test_the_frozen_void_rule_passes_at_24_hours_and_fails_just_under() -> None:
    """prereg/phase2-1-void.json (addendum 2, point 3): phase 2 is void unless each pair has at
    least 432,000 held-out test windows (24 h at 200 ms); a missing output is void too."""
    bands = json.loads((Path(__file__).parent.parent / "prereg/phase2-1-void.json").read_text())
    assert {c["id"]: (c["source"], c["path"], c.get("lo"), c.get("hi")) for c in bands["claims"]} == {
        "V-btcusd": ("seq-btcusd", "test_windows", 432000, None),
        "V-ethusd": ("seq-ethusd", "test_windows", 432000, None),
    }

    def results(btc: int | None, eth: int | None) -> list[str]:
        src = {
            f"seq-{p}": {"test_windows": n} for p, n in (("btcusd", btc), ("ethusd", eth)) if n is not None
        }
        return [r["result"] for r in grade_offline(src, bands)["claims"]]

    assert results(432000, 432000) == ["pass", "pass"]
    assert results(431999, 432000) == ["fail", "pass"]
    assert results(432000, 431999) == ["pass", "fail"]
    assert results(10**7, None) == ["pass", "no_data"]

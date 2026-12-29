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

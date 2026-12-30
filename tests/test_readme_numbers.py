"""README figures against their sources, rounded against us.

The rule: a figure in our favour (an R² gain, a model's lead, an L2 overfill ratio, which is
the headline effect) is cut down; a figure against us or a cost (bytes per message, a defect
share, how far a fixed-up result moved) is rounded up. Each figure below is recomputed from a
committed source and must appear in the README exactly as the rule gives it.
"""

import math
import re
from pathlib import Path

ROOT = Path(__file__).parent.parent
README = (ROOT / "README.md").read_text()
DECISIONS = (ROOT / "DECISIONS.md").read_text()


def down(x: float, places: int) -> str:
    q = 10**places
    return f"{math.floor(x * q + 1e-9) / q:.{places}f}"


def up(x: float, places: int) -> str:
    q = 10**places
    return f"{math.ceil(x * q - 1e-9) / q:.{places}f}"


def flat(text: str) -> str:
    return re.sub(r"\s+", " ", text)


def has(phrase: str, text: str = README) -> bool:
    return flat(phrase) in flat(text)


def fold_table() -> dict[str, list[dict[str, float]]]:
    """The development fold table of prereg/phase2-1.md, by pair."""
    rows: dict[str, list[dict[str, float]]] = {}
    cols = ["r1", "s1", "r10", "s10", "r60", "s60"]
    for line in (ROOT / "prereg/phase2-1.md").read_text().splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) == 11 and cells[0] in ("BTC/USD", "ETH/USD"):
            rows.setdefault(cells[0], []).append(dict(zip(cols, map(float, cells[4:10]), strict=True)))
    assert {k: len(v) for k, v in rows.items()} == {"BTC/USD": 3, "ETH/USD": 3}
    return rows


def test_phase2_development_figures() -> None:
    t = fold_table()
    both = t["BTC/USD"] + t["ETH/USD"]
    for h, label in (("r1", "1 s mid move"), ("r10", "10 s move")):
        lo, hi = min(r[h] for r in both) * 100, max(r[h] for r in both) * 100
        # a gain: both ends cut down
        assert has(f"{down(lo, 2)} to {down(hi, 2)}% of"), (label, lo, hi)
    lo, hi = min(r["r60"] for r in both) * 100, max(r["r60"] for r in both) * 100
    assert has(f"nothing at 60 s ({down(lo, 2)} to {down(hi, 2)}%)")
    # BTC: the sequence model loses to the ridge in every cell
    assert all(r[s] < r[q] for r in t["BTC/USD"] for q, s in (("r1", "s1"), ("r10", "s10"), ("r60", "s60")))
    eth = t["ETH/USD"]
    lead1 = [r["s1"] - r["r1"] for r in eth]
    assert min(lead1) > 0
    assert has(f"by {down(min(lead1), 4)} to {down(max(lead1), 4)} in R²")
    gap10 = [r["s10"] - r["r10"] for r in eth]
    assert has("mixed at 10 s (" + ", ".join(f"{g:+.4f}" for g in gap10) + ")")
    loss60 = [r["s60"] - r["r60"] for r in eth]
    assert max(loss60) < 0
    # a loss shown at full size: the larger magnitude rounded up, the smaller cut down
    assert has(f"60 s in all three (-{up(-min(loss60), 4)} to -{down(-max(loss60), 4)})")


def test_l2_overfill_ratios_and_change_sizes() -> None:
    # (L3, L2 low, L2 high) per pair, first and second recording, before and after the fix,
    # as the README's count lines give them
    counts = {
        "rec1 BTC": ((51, 134, 239), (51, 134, 265)),
        "rec1 ETH": ((39, 264, 307), (39, 264, 310)),
        "rec2 BTC": ((214, 561, 762), (210, 559, 832)),
        "rec2 ETH": ((102, 823, 851), (102, 824, 856)),
    }
    assert has("The five L2 models count 134 to 265 and 264 to 310")
    assert has("L3 210 and 102, the five L2 models 559 to 832 and 824 to 856")
    assert has("L3 51 and 39, the five L2 models 134 to 239 and 264 to 307")
    assert has("L3 214 and 102, L2 561 to 762 and 823 to 851")

    def rng(c: tuple[int, int, int]) -> str:
        return f"{down(c[1] / c[0], 1)}-{down(c[2] / c[0], 1)}"

    b1, e1, b2, e2 = (counts[k] for k in ("rec1 BTC", "rec1 ETH", "rec2 BTC", "rec2 ETH"))
    assert has(
        f"went from {rng(b1[0])} to {rng(b1[1])} times (BTC/USD) and from {rng(e1[0])} to {rng(e1[1])} times"
    )
    assert has(f"from {rng(b2[0])} to {rng(b2[1])} (BTC/USD) and stayed at {rng(e2[1])} (ETH/USD)")
    assert rng(e2[0]) == rng(e2[1])
    # pro-rata's rise works for L2 (more overfill): cut down
    assert has(
        f"rose {down((265 - 239) / 239 * 100, 1)}% (first recording) and {down((832 - 762) / 762 * 100, 1)}% (second)"
    )
    # the four other L2 models on BTC/USD, second recording: each fell, by under 2%
    before, after = (569, 577, 635, 561), (566, 570, 625, 559)
    assert has("went from 569, 577, 635, 561 to 566, 570, 625, 559")
    assert all(0 < (b - a) / b < 0.02 for b, a in zip(before, after, strict=True))
    # D-14: how far L3 moved on the 12-minute recording is against us: rounded up
    assert has(f"by {up((214 - 210) / 214 * 100, 1)}% (214 to 210)", DECISIONS)


def test_storage_and_exponent_share() -> None:
    # be6df94's body: first span 28,791,663 bytes (coverage.jsonl), 3,475,711 lines; 471 of 45,585
    assert has(f"{up(28_791_663 / 3_475_711, 1)} bytes per message")
    assert has(f"({up(28_791_663 / 1e6, 1)} MB for 3,475,711 messages)")
    assert has(f"471 of 45,585 messages ({up(471 / 45_585 * 100, 2)}%)")


def test_the_rounding_helpers_round_the_way_they_say() -> None:
    assert (down(4.75, 2), down(4.759, 2), up(8.284, 1), up(1.0332, 2), down(-0.0002 * 100, 2)) == (
        "4.75",
        "4.75",
        "8.3",
        "1.04",
        "-0.02",
    )

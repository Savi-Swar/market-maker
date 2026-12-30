"""Write the phase 2 variants' bands, void and protocol files from the development parts.

Usage: ``uv run python scripts/variant_bands.py PART.json PART.json PART.json --whole ALL.json
--out-dir prereg`` (the ``score-variants --part K 3`` outputs of the development replays, and the
output for all of them). The rule is ``market_maker.variants.band``; a test holds the committed files equal to what this writes.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from market_maker.variants import bands_from_parts, protocol_bands, void_bands


def dump(obj: object) -> str:
    return json.dumps(obj, indent=1) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("parts", nargs="+")
    ap.add_argument("--whole", required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()
    parts = [json.loads(Path(p).read_text()) for p in args.parts]
    whole = json.loads(Path(args.whole).read_text())
    out = Path(args.out_dir)
    (out / "phase2-variants-bands.json").write_text(dump(bands_from_parts(parts, whole)))
    (out / "phase2-variants-void.json").write_text(dump(void_bands()))
    (out / "phase2-variants-protocol.json").write_text(dump(protocol_bands()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

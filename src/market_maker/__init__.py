"""Paper market maker on Bitstamp's public order-level feed, with exact queue simulation."""

from __future__ import annotations

import argparse
import sys


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="market-maker", description=__doc__)
    ap.parse_args(argv)
    return 0


if __name__ == "__main__":
    sys.exit(main())

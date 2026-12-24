"""Fail if any frozen prediction file was edited instead of appended to.

Adapted from Savi-Swar/prediction-markets scripts/check_prereg_frozen.py.

Three independent checks, all byte-prefix rules (corrections go in dated addenda):

1. Manifest: every line of prereg/frozen-manifest.tsv pins a pushed version of a file (path,
   byte length, sha256); the file's first <length> bytes must hash to that sha256. A file's
   full current length must equal its longest pinned length (each push of an addendum adds a
   line), and every file under prereg/ must be pinned. Needs no git history.
2. History: for every file under prereg/ and every manifest path, every committed version on
   HEAD's history must be a byte prefix of the working-tree file (so a manifest line added in
   any commit cannot be rewritten).
   Skipped (and said so) outside a git repository or in a shallow clone.
3. Refs: as 2, against each remote ref already contained in HEAD (or --base).
"""

from __future__ import annotations

import argparse
import hashlib
import subprocess
import sys
from pathlib import Path

MANIFEST = Path("prereg/frozen-manifest.tsv")


def git(*args: str) -> str:
    return subprocess.run(["git", *args], check=True, capture_output=True, text=True).stdout


def git_bytes(*args: str) -> bytes:
    return subprocess.run(["git", *args], check=True, capture_output=True).stdout


def read_manifest(path: Path = MANIFEST) -> list[tuple[str, int, str]]:
    rows = []
    for line in path.read_text().splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        name, length, sha, *_ = line.split("\t")
        rows.append((name, int(length), sha))
    return rows


def check_manifest(bad: list[str]) -> int:
    """Every pinned prefix holds, every frozen file's full current length is pinned, and every
    file under prereg/ (other than the manifest itself) is in the manifest."""
    if not MANIFEST.exists():
        bad.append(f"{MANIFEST}: missing")
        return 0
    rows = read_manifest()
    n = 0
    longest: dict[str, int] = {}
    for name, length, sha in rows:
        longest[name] = max(longest.get(name, 0), length)
        p = Path(name)
        if not p.exists():
            bad.append(f"{name}: deleted (pinned in manifest)")
            continue
        head = p.read_bytes()[:length]
        if len(head) < length or hashlib.sha256(head).hexdigest() != sha:
            bad.append(f"{name}: first {length} bytes no longer match the pinned sha256 {sha[:12]}")
        n += 1
    for name, length in longest.items():
        p = Path(name)
        if p.exists() and p.stat().st_size != length:
            bad.append(
                f"{name}: {p.stat().st_size} bytes but the longest pinned version is {length};"
                " pin the new version with a manifest line"
            )
    for p in sorted(Path("prereg").rglob("*")):
        if p.is_file() and p != MANIFEST and p.as_posix() not in longest:
            bad.append(f"{p.as_posix()}: frozen file not in the manifest")
    return n


def in_full_repo() -> bool:
    try:
        return git("rev-parse", "--is-shallow-repository").strip() == "false"
    except (subprocess.CalledProcessError, FileNotFoundError):
        return False


def tracked_paths() -> list[str]:
    names = set(git("ls-files", "--", "prereg/").split())
    if MANIFEST.exists():
        names |= {n for n, _, _ in read_manifest()}
    return sorted(names)


def check_history(bad: list[str]) -> int:
    """Every committed version of each frozen file on HEAD's history must be a byte prefix of
    the working file, so no committed line (manifest lines included) can be rewritten."""
    n = 0
    for name in tracked_paths():
        commits = git("log", "--format=%H", "--", name).split()  # newest first
        if not commits:
            continue  # not committed yet
        p = Path(name)
        if not p.exists():
            bad.append(f"{name}: deleted (committed in {commits[-1][:12]})")
            n += 1
            continue
        current = p.read_bytes()
        for c in reversed(commits):  # oldest first, so the first failure names the earliest version
            try:
                version = git_bytes("show", f"{c}:{name}")
            except subprocess.CalledProcessError:
                continue  # the file is absent in that commit (deleted there)
            if not current.startswith(version):
                bad.append(f"{name}: no longer a byte prefix of its version in {c[:12]}")
                break
        n += 1
    return n


def refs_to_check(base: str | None) -> list[str]:
    if base:
        return [base]
    out = git("for-each-ref", "--format=%(refname:short)", "refs/remotes/origin")
    refs = [r for r in out.split() if r not in ("origin/HEAD", "origin")]
    return [
        r for r in refs if subprocess.run(["git", "merge-base", "--is-ancestor", r, "HEAD"]).returncode == 0
    ]


def check_refs(bad: list[str], base: str | None) -> int:
    n = 0
    for ref in refs_to_check(base):
        try:
            names = git("ls-tree", "-r", "--name-only", ref, "--", "prereg/").split()
        except subprocess.CalledProcessError:
            continue
        for name in names:
            frozen = git_bytes("show", f"{ref}:{name}")
            p = Path(name)
            if not p.exists():
                bad.append(f"{name}: deleted (frozen on {ref})")
            elif not p.read_bytes().startswith(frozen):
                bad.append(f"{name}: no longer a byte prefix of {ref}:{name}")
            n += 1
    return n


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=None, help="ref holding frozen versions (default: contained remotes)")
    args = ap.parse_args(argv)
    bad: list[str] = []
    if not MANIFEST.exists() and not any(Path("prereg").glob("*")):
        print("frozen-text check ok (nothing frozen yet: no prereg/ files)")
        return 0
    n_manifest = check_manifest(bad)
    if in_full_repo():
        n_history = check_history(bad)
        n_refs = check_refs(bad, args.base)
        detail = f"{n_manifest} pinned, {n_history} history-checked, {n_refs} on remote refs"
    else:
        detail = f"{n_manifest} pinned; history and ref checks skipped (no full git history)"
    if bad:
        print("pre-registration frozen-text check FAILED:", *bad, sep="\n  ")
        return 1
    if n_manifest == 0:
        print("pre-registration frozen-text check FAILED: manifest pins nothing")
        return 1
    print(f"pre-registration frozen-text check ok ({detail})")
    return 0


if __name__ == "__main__":
    sys.exit(main())

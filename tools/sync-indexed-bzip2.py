#!/usr/bin/env python3
"""Sync the vendored indexed_bzip2 subset in lzbench with a librapidarchive ref.

lzbench deliberately vendors codec sources instead of using submodules.  This script updates only
the files that are already vendored for indexed_bzip2.  It does not blindly copy whole directories
and it never deletes anything unless ``--prune`` is given.

Typical use, from the lzbench root:

    python3 tools/sync-indexed-bzip2.py --ref 2.0.0 --dry-run
    python3 tools/sync-indexed-bzip2.py --ref 2.0.0 --update-version

The default ref is the version already recorded for indexed_bzip2 in ``bench/lzbench.h``.  Use
``--ref dev`` to sync to the development branch before the release tag exists.

The script updates the codec files and, with ``--update-version``, the version strings in
``bench/lzbench.h`` and ``README.md``.  It prints a suggested ``CHANGELOG`` line and warns when
``mk/indexed_bzip2.mk`` needs a new object entry.

The bzip2 and libsais prefix headers are part of the upstream vendored sources.  Review the
changes with ``--dry-run --diff`` before writing.
"""

import argparse
import difflib
import io
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE = Path(os.environ.get("LIBRAPIDARCHIVE_SOURCE", ROOT.parent / "librapidarchive"))
VENDOR = ROOT / "bwt" / "librapidarchive"

# Files copied from each directory.  The list is the current vendored selection, not the whole
# upstream directory.  New upstream files are reported separately.
DIRECTORIES = {
    "src/core": "src/core",
    "src/filereader": "src/filereader",
    "src/indexed_bzip2": "src/indexed_bzip2",
}

BZIP2_FILES = [
    "AUTHORS", "COPYING", "NEWS.md", "README.md",
    "blocksort.c", "bzip2_prefix.h", "bzlib.c", "bzlib.h", "bzlib_private.h",
    "compress.c", "crctable.c", "huffman.c", "randtable.c",
]

# vendored path -> path inside the libsais submodule
LIBSAIS_FILES = {
    "src/external/libsais/src/libsais.c": "src/libsais.c",
    "src/external/libsais/include/libsais.h": "include/libsais.h",
    "src/external/libsais/VERSION": "VERSION",
    "src/external/libsais/LICENSE": "LICENSE",
    "src/external/libsais/README.md": "README.md",
    "src/external/libsais/CHANGES": "CHANGES",
}

ROOT_FILES = {
    "LICENSE-APACHE": "LICENSE-APACHE",
    "LICENSE-MIT": "LICENSE-MIT",
}

EXTRA_FILES = {
    "src/external/bzip2_version/bz_version.h": "src/external/bzip2_version/bz_version.h",
    "src/external/libsais_prefix.h": "src/external/libsais_prefix.h",
}

LOCAL_ONLY = set()

# Files that exist upstream but are deliberately not vendored.  A new upstream file that is not in
# this set is reported so that the maintainer can decide whether the lzbench build needs it.
NOT_VENDORED = {
    "src/core": {
        "CMakeLists.txt", "AlignedAllocator.hpp", "DataGenerators.hpp", "FileRanges.hpp",
        "Memory.hpp", "ScopedGIL.hpp", "SimpleRunLengthEncoding.hpp", "TestHelpers.hpp",
        "VectorView.hpp",
    },
    "src/filereader": {
        "CMakeLists.txt", "Buffered.hpp", "Python.hpp", "StreamAdapter.hpp",
    },
    "src/indexed_bzip2": {
        "CMakeLists.txt",
    },
}


def die(message):
    print(f"error: {message}", file=sys.stderr)
    sys.exit(1)


def run_git(cwd, *args, binary=False):
    result = subprocess.run(
        ["git", "-C", str(cwd)] + list(args),
        capture_output=True,
        text=not binary,
        check=False,
    )
    if result.returncode:
        stderr = result.stderr.decode("utf-8", "replace") if binary else result.stderr
        raise RuntimeError(f"git {' '.join(args)} failed: {stderr.strip()}")
    return result.stdout


def try_resolve_commit(source, ref):
    try:
        return run_git(source, "rev-parse", "--verify", f"{ref}^{{commit}}").strip()
    except RuntimeError:
        return None


def resolve_ref(source, ref):
    commit = try_resolve_commit(source, ref)
    if commit is not None:
        return ref, commit
    if not ref.startswith("v"):
        alternate = "v" + ref
        commit = try_resolve_commit(source, alternate)
        if commit is not None:
            return alternate, commit
    die(f"ref {ref!r} not found in {source}; pass --ref dev, v{ref}, or the release tag name")


def archive_tree(source, ref, paths):
    """Extract the given paths at ref into a temporary directory and return its path."""
    temp = tempfile.mkdtemp(prefix="lzbench-sync-")
    try:
        data = run_git(source, "archive", "--format=tar", ref, "--", *paths, binary=True)
        with tarfile.open(fileobj=io.BytesIO(data)) as archive:
            archive.extractall(temp)
    except Exception:
        shutil.rmtree(temp, ignore_errors=True)
        raise
    return Path(temp)


def archive_libsais(source, ref, libsais_path):
    """Extract the libsais files pinned by the source ref's gitlink."""
    gitlink = run_git(source, "rev-parse", f"{ref}:src/external/libsais").strip()
    submodule = libsais_path or (source / "src/external/libsais")
    if not submodule.is_dir():
        die(f"libsais submodule is not available at {submodule}; use --keep-libsais or --libsais PATH")

    try:
        run_git(submodule, "cat-file", "-e", gitlink)
    except RuntimeError:
        print(f"libsais commit {gitlink[:12]} is not in {submodule}; trying to fetch it", file=sys.stderr)
        try:
            run_git(submodule, "fetch", "--quiet", "origin", gitlink)
        except RuntimeError:
            die(
                f"cannot read libsais commit {gitlink[:12]}; run "
                f"`git -C {source} submodule update --init src/external/libsais` "
                "or pass --keep-libsais"
            )

    paths = sorted(set(LIBSAIS_FILES.values()))
    temp = tempfile.mkdtemp(prefix="lzbench-libsais-")
    try:
        data = run_git(submodule, "archive", "--format=tar", gitlink, "--", *paths, binary=True)
        with tarfile.open(fileobj=io.BytesIO(data)) as archive:
            archive.extractall(temp)
    except Exception:
        shutil.rmtree(temp, ignore_errors=True)
        raise
    return Path(temp), gitlink


def read_text(path):
    return path.read_text(encoding="utf-8")


def write_text(path, text):
    path.write_text(text, encoding="utf-8")


def current_lzbench_version():
    text = read_text(ROOT / "bench" / "lzbench.h")
    match = re.search(r'"indexed_bzip2 ([^"]+)"', text)
    if not match:
        die("could not find the indexed_bzip2 version in bench/lzbench.h")
    return match.group(1)


def upstream_version(source, ref):
    text = run_git(source, "show", f"{ref}:python/indexed_bzip2/pyproject.toml")
    match = re.search(r'^version\s*=\s*"([^"]+)"', text, re.M)
    if not match:
        die(f"could not read the indexed_bzip2 version from python/indexed_bzip2/pyproject.toml at {ref}")
    return match.group(1)


def collect_files(source_tree, libsais_tree, keep_libsais=False):
    """Return (files, local_only, new_files, missing_upstream).

    files maps vendored relative path -> source Path.
    new_files maps vendored relative path -> source Path for source files not currently vendored.
    missing_upstream is the set of vendored paths with no source counterpart.
    """
    files = {}
    new_files = {}
    missing_upstream = set()

    for vendored_dir, source_dir in DIRECTORIES.items():
        dest_dir = VENDOR / vendored_dir
        source_path = source_tree / source_dir
        vendored_names = {p.name for p in dest_dir.iterdir() if p.is_file()}
        for name in sorted(vendored_names):
            candidate = source_path / name
            if candidate.is_file():
                files[f"{vendored_dir}/{name}"] = candidate
            else:
                missing_upstream.add(f"{vendored_dir}/{name}")
        for candidate in sorted(source_path.iterdir()):
            if not candidate.is_file():
                continue
            if candidate.name in vendored_names:
                continue
            if candidate.name in NOT_VENDORED.get(vendored_dir, set()):
                continue
            new_files[f"{vendored_dir}/{candidate.name}"] = candidate

    bzip2_source = source_tree / "src/external/bzip2"
    for name in BZIP2_FILES:
        candidate = bzip2_source / name
        if candidate.is_file():
            files[f"src/external/bzip2/{name}"] = candidate
        else:
            missing_upstream.add(f"src/external/bzip2/{name}")
    for candidate in sorted(bzip2_source.iterdir()):
        if not candidate.is_file():
            continue
        if candidate.name in BZIP2_FILES or candidate.name == "decompress.c":
            continue
        if candidate.suffix in (".c", ".h"):
            new_files[f"src/external/bzip2/{candidate.name}"] = candidate

    if keep_libsais:
        for rel in LIBSAIS_FILES:
            if not (VENDOR / rel).is_file():
                die(f"vendored libsais file is missing: {VENDOR / rel}")
    else:
        for rel, source_rel in LIBSAIS_FILES.items():
            candidate = libsais_tree / source_rel
            if candidate.is_file():
                files[rel] = candidate
            else:
                missing_upstream.add(rel)

    tracked = run_git(ROOT, "ls-files", "--", "bwt/librapidarchive/src/external/libsais")
    for tracked_path in tracked.splitlines():
        if not (ROOT / tracked_path).is_file():
            continue
        rel = Path(tracked_path).relative_to("bwt/librapidarchive").as_posix()
        if rel not in LIBSAIS_FILES and rel not in LOCAL_ONLY:
            missing_upstream.add(rel)

    for name, rel in {**ROOT_FILES, **EXTRA_FILES}.items():
        candidate = source_tree / rel
        if candidate.is_file():
            files[name] = candidate
        else:
            missing_upstream.add(name)

    local_only = {}
    for rel in sorted(LOCAL_ONLY):
        candidate = VENDOR / rel
        if not candidate.is_file():
            die(f"local-only file is missing: {candidate}")
        local_only[rel] = candidate

    return files, local_only, new_files, missing_upstream


def file_changes(files, new_files, add_new):
    updates = []
    additions = []
    for rel, source in sorted(files.items()):
        dest = VENDOR / rel
        if not dest.exists():
            additions.append((rel, source))
        elif dest.read_bytes() != source.read_bytes():
            updates.append((rel, source))
    if add_new:
        for rel, source in sorted(new_files.items()):
            dest = VENDOR / rel
            additions.append((rel, source))
    return updates, additions


def print_diff(updates):
    for rel, source in updates:
        dest = VENDOR / rel
        old = dest.read_text(encoding="utf-8", errors="replace").splitlines()
        new = source.read_text(encoding="utf-8", errors="replace").splitlines()
        print(f"\n--- {rel}")
        for line in difflib.unified_diff(old, new, fromfile=f"a/{rel}", tofile=f"b/{rel}", lineterm=""):
            print(line)


def check_mk(source_tree):
    mk = read_text(ROOT / "mk" / "indexed_bzip2.mk")
    listed = set(re.findall(r"\b([A-Za-z0-9_]+)\.o\b", mk))
    required = {Path(name).stem for name in BZIP2_FILES if name.endswith(".c")}
    # decompress.c is deliberately not vendored: lzbench uses the librapidarchive decoder.
    required.add("libsais")
    missing = sorted(required - listed)
    if missing:
        print(
            "warning: mk/indexed_bzip2.mk does not list objects for: " + ", ".join(missing),
            file=sys.stderr,
        )
    else:
        print("mk object list: ok")


def update_version(upstream, dry_run):
    old = current_lzbench_version()
    changed = []
    if old != upstream:
        header = ROOT / "bench" / "lzbench.h"
        text = read_text(header)
        text, count = re.subn(
            rf'"indexed_bzip2 {re.escape(old)}"',
            f'"indexed_bzip2 {upstream}"',
            text,
            count=1,
        )
        if count:
            changed.append((header, text))
        readme = ROOT / "README.md"
        text = read_text(readme)
        text, count = re.subn(
            r"(\| \[indexed_bzip2 )([^\]]+)(\]\([^)]*\) \| )([0-9-]+)( \|)",
            rf"\g<1>{upstream}\g<3>{date.today().isoformat()}\g<5>",
            text,
            count=1,
        )
        if count:
            changed.append((readme, text))
    if changed:
        for path, text in changed:
            print(f"{'would update' if dry_run else 'updating'} {path}")
            if not dry_run:
                write_text(path, text)
    else:
        print(f"version strings already say {upstream}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE,
                        help=f"librapidarchive checkout (default: {DEFAULT_SOURCE})")
    parser.add_argument("--ref", default=None,
                        help="librapidarchive ref (default: the indexed_bzip2 version in bench/lzbench.h, "
                             "with a v-prefix fallback)")
    parser.add_argument("--libsais", type=Path, default=None,
                        help="libsais submodule checkout (default: SOURCE/src/external/libsais)")
    parser.add_argument("--keep-libsais", action="store_true",
                        help="do not update the vendored libsais files")
    parser.add_argument("--add-new", action="store_true",
                        help="copy new upstream files that are not in the current vendored selection")
    parser.add_argument("--prune", action="store_true",
                        help="delete vendored files that no longer exist upstream")
    parser.add_argument("--update-version", action="store_true",
                        help="update bench/lzbench.h and README.md version strings")
    parser.add_argument("--dry-run", action="store_true", help="show changes without writing")
    parser.add_argument("--diff", action="store_true", help="show unified diffs for changed text files")
    parser.add_argument("--force", action="store_true",
                        help="write even when the vendored tree or version files have local changes")
    args = parser.parse_args()

    source = args.source.resolve()
    if not (source / ".git").exists():
        die(f"{source} is not a git checkout")
    ref = args.ref or current_lzbench_version()
    ref, ref_commit = resolve_ref(source, ref)
    version = upstream_version(source, ref)
    current = current_lzbench_version()
    print(f"librapidarchive {ref} ({ref_commit[:12]}), indexed_bzip2 {version}, lzbench has {current}")

    if not args.dry_run and not args.force:
        status = run_git(
            ROOT, "status", "--porcelain", "--",
            "bwt/librapidarchive", "bench/lzbench.h", "README.md",
        )
        if status.strip():
            die("the vendored tree or version files have local changes; commit them or pass --force")

    source_tree = archive_tree(
        source, ref,
        ["src/core", "src/filereader", "src/indexed_bzip2", "src/external/bzip2",
         "src/external/bzip2_version", "src/external/libsais_prefix.h",
         "LICENSE-APACHE", "LICENSE-MIT"],
    )
    libsais_tree = None
    if not args.keep_libsais:
        libsais_tree, libsais_commit = archive_libsais(source, ref, args.libsais)
        print(f"libsais {libsais_commit[:12]}")
    else:
        print("libsais: kept as is")

    try:
        files, local_only, new_files, missing = collect_files(
            source_tree, libsais_tree, keep_libsais=args.keep_libsais)
        updates, additions = file_changes(files, new_files, args.add_new)

        print(f"local-only files kept: {', '.join(sorted(local_only)) or 'none'}")
        if new_files:
            print("new upstream files not vendored:")
            for rel in sorted(new_files):
                print(f"  {rel}{' (will add)' if args.add_new else ' (use --add-new to add)'}")
        if missing:
            print("vendored files with no upstream counterpart:")
            for rel in sorted(missing):
                print(f"  {rel}{' (will prune)' if args.prune else ' (use --prune to remove)'}")

        if args.diff and updates:
            print_diff(updates)

        for rel, source_path in additions:
            print(f"{'would add' if args.dry_run else 'add'} {rel}")
            if not args.dry_run:
                dest = VENDOR / rel
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(source_path.read_bytes())
        for rel, source_path in updates:
            print(f"{'would update' if args.dry_run else 'update'} {rel}")
            if not args.dry_run:
                (VENDOR / rel).write_bytes(source_path.read_bytes())

        if args.prune and missing and not args.dry_run:
            for rel in sorted(missing):
                (VENDOR / rel).unlink()
                print(f"pruned {rel}")

        if args.update_version:
            update_version(version, args.dry_run)
        elif current == version:
            print(f"version strings already say {version}")
            print(f"CHANGELOG suggestion: - synced vendored indexed_bzip2 sources with {ref}")
        else:
            print(f"version strings: bench/lzbench.h and README.md say {current}; use --update-version for {version}")
            print(f"CHANGELOG suggestion: - updated indexed_bzip2 to {version} (sync with {ref})")

        check_mk(source_tree)
    finally:
        shutil.rmtree(source_tree, ignore_errors=True)
        if libsais_tree:
            shutil.rmtree(libsais_tree, ignore_errors=True)


if __name__ == "__main__":
    main()

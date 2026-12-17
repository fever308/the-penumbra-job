#!/usr/bin/env python3
"""Release-hygiene and GPLv3 compliance gate for The Penumbra Job.

Checks (all pure stdlib, zero network, zero game files):
  1. No proprietary SDK includes/headers (e.g. Rtxdi/, LicenseRef-NvidiaProprietary)
     in tracked repository sources or optional --scan-dir directories.
  2. No hardcoded personal/user paths, private UNC shares, or optional local-denylist
     host/path patterns in tracked files.
  3. No prohibited asset or binary extensions in git-tracked files.
  4. Optional local-denylist identifier checks on maintained public-facing docs/metadata
     (pass via --denylist <json> or LARP_HYGIENE_DENYLIST; keep the file untracked).
  5. Every tracked .dxil has an adjacent .hlsl or documented source entry (or is on the
     shrinking legacy/pending debt list; new sourceless .dxil binaries fail).
  6. Optional --binary <path> scan for embedded user paths, PDB strings, and optional
     local-denylist patterns.
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import re
import subprocess
import sys

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent

PROPRIETARY_RX = re.compile(
    r'(#\s*include\s*[<"]\s*(?:Rtxdi|rtxdi|rtxntc|nrd|nvngx|nvsdk)/|LicenseRef-NvidiaProprietary|NVIDIA\s+RTX\s+SDKs\s+LICENSE)',
    re.I,
)
# Allow the notice file and this script to explain the restriction.
PROPRIETARY_ALLOW = {
    "THIRD-PARTY-NOTICES.md",
    "AGENTS.md",
    "tools/check_release_hygiene.py",
}

GENERIC_PERSONAL_PATTERNS = [
    r'C:\\Users\\[A-Za-z0-9._-]+',
    r'\\\\(?:10|192\.168|172\.(?:1[6-9]|2\d|3[01]))\.',
]
PERSONAL_ALLOW = {
    "crates/larp-hle/src/modules/storage.rs",           # upstream placeholder
    "launcher/src-tauri/src/diagnostics/redact.rs",     # upstream redaction unit test
}

FORBIDDEN_EXTS = {
    ".rpf", ".xvd", ".xvc", ".sarc", ".dll", ".exe", ".pdb", ".lib",
    ".pak", ".bik", ".bk2", ".wem", ".awc", ".ytd", ".ydr", ".ydd",
    ".yft", ".ymap", ".ytyp", ".ysc", ".dds", ".zip", ".7z", ".gz", ".tar",
}

PUBLIC_DOCS = [
    "README.md",
    "CONTRIBUTING.md",
    "THIRD-PARTY-NOTICES.md",
    ".github/FUNDING.yml",
    ".github/ISSUE_TEMPLATE/config.yml",
    ".github/ISSUE_TEMPLATE/bug_report.yml",
    ".github/ISSUE_TEMPLATE/feature_request.yml",
    ".github/pull_request_template.md",
    "crates/larp-pt-contract/README.md",
    "crates/larp-pt-contract/Cargo.toml",
]

# DXILs compiled from a shared/multi-entry HLSL file already committed in the repo.
DXIL_SHARED_SOURCE = {
    "crates/larp-gpu/src/rt/pt_snapshot_lights_v2.dxil": "crates/larp-gpu/src/rt/pt_match_lights_v2.hlsl",
    "crates/larp-gpu/src/rt/sharc_update.dxil": "crates/larp-gpu/src/rt/sharc_update_resolve.hlsl",
    "crates/larp-gpu/src/rt/sharc_resolve.dxil": "crates/larp-gpu/src/rt/sharc_update_resolve.hlsl",
}

# Shrinking debt list of pre-existing DXILs awaiting HLSL import or clean-room removal.
# Do NOT add new entries here; remove entries as sources are committed.
DXIL_PENDING_DEBT: set[str] = set()

GENERIC_BINARY_PATTERNS = [
    r'C:\\Users\\[A-Za-z0-9._-]+',
    r'[A-Za-z]:\\[^\x00"]{1,180}\.pdb',
]


def _compile_or(patterns: list[str]) -> re.Pattern[str] | None:
    cleaned = [p for p in patterns if p]
    if not cleaned:
        return None
    return re.compile("(" + "|".join(cleaned) + ")", re.I)


def load_denylist(paths: list[str]) -> dict[str, list[str]]:
    merged: dict[str, list[str]] = {
        "personal_paths": [],
        "public_doc_forbidden": [],
        "binary_leaks": [],
    }
    for raw in paths:
        p = pathlib.Path(raw)
        if not p.is_file():
            raise FileNotFoundError(f"denylist file not found: {p}")
        data = json.loads(p.read_text(encoding="utf-8"))
        for key in merged:
            vals = data.get(key, [])
            if vals:
                merged[key].extend(str(v) for v in vals)
    return merged


def git_tracked_files(repo: pathlib.Path) -> list[str]:
    out = subprocess.check_output(["git", "-C", str(repo), "ls-files"], text=True)
    return [ln for ln in out.splitlines() if ln]


def is_binary(raw: bytes) -> bool:
    return b"\x00" in raw[:4096]


def scan_repo(
    repo: pathlib.Path,
    strict_dxil: bool,
    personal_rx: re.Pattern[str] | None,
    public_doc_rx: re.Pattern[str] | None,
) -> list[str]:
    errors: list[str] = []
    tracked = git_tracked_files(repo)

    for rel in tracked:
        p = repo / rel
        if not p.is_file():
            continue
        ext = p.suffix.lower()
        if ext in FORBIDDEN_EXTS:
            errors.append(f"[ext] forbidden tracked binary/asset extension: {rel}")
            continue
        if ext == ".dxil":
            adj = p.with_suffix(".hlsl")
            shared = DXIL_SHARED_SOURCE.get(rel)
            has_src = adj.is_file() or (shared is not None and (repo / shared).is_file())
            if not has_src:
                if strict_dxil or rel not in DXIL_PENDING_DEBT:
                    errors.append(f"[dxil-source] tracked .dxil missing HLSL source: {rel}")
            continue

        raw = p.read_bytes()
        if is_binary(raw):
            continue
        txt = raw.decode("utf-8", errors="replace")

        if rel not in PROPRIETARY_ALLOW:
            for m in PROPRIETARY_RX.finditer(txt):
                errors.append(f"[license] proprietary SDK reference in {rel}: {m.group(0)!r}")
                break

        if personal_rx is not None and rel not in PERSONAL_ALLOW:
            for m in personal_rx.finditer(txt):
                errors.append(f"[privacy] personal/machine path in {rel}: {m.group(0)!r}")
                break

    if public_doc_rx is not None:
        for rel in PUBLIC_DOCS:
            p = repo / rel
            if not p.is_file():
                errors.append(f"[public-doc] missing expected file: {rel}")
                continue
            txt = p.read_text(encoding="utf-8", errors="replace")
            hits = sorted({m.group(0) for m in public_doc_rx.finditer(txt)})
            if hits:
                errors.append(f"[public-doc] forbidden identifier(s) in {rel}: {hits[:8]}")

    return errors


def scan_dir(root: pathlib.Path) -> list[str]:
    errors: list[str] = []
    if not root.is_dir():
        return [f"[scan-dir] directory not found: {root}"]
    for p in sorted(root.rglob("*")):
        if not p.is_file() or p.suffix.lower() not in {".hlsl", ".hlsli", ".h", ".rs", ".py", ".md"}:
            continue
        txt = p.read_text(encoding="utf-8", errors="replace")
        for m in PROPRIETARY_RX.finditer(txt):
            errors.append(f"[scan-dir/license] {p.relative_to(root)}: {m.group(0)!r}")
            break
    return errors


def scan_binary(path: pathlib.Path, binary_rx: re.Pattern[str] | None) -> list[str]:
    if not path.is_file():
        return [f"[binary] file not found: {path}"]
    if binary_rx is None:
        return []
    raw = path.read_bytes().decode("latin-1")
    hits = sorted({m.group(0) for m in binary_rx.finditer(raw)})
    if hits:
        return [f"[binary] {path.name}: {len(hits)} leaked path/host string(s), e.g. {hits[:5]}"]
    return []


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--strict-dxil", action="store_true", help="Fail even on DXILs in DXIL_PENDING_DEBT")
    ap.add_argument("--scan-dir", action="append", default=[], help="Extra external directory to check for proprietary SDK includes")
    ap.add_argument("--binary", action="append", default=[], help="Compiled executable/DLL to scan for embedded user paths / PDB strings")
    ap.add_argument(
        "--denylist",
        action="append",
        default=[],
        help="Optional untracked JSON file supplying personal_paths / public_doc_forbidden / binary_leaks regexes (also reads LARP_HYGIENE_DENYLIST)",
    )
    args = ap.parse_args(argv)

    denylist_paths = list(args.denylist)
    env_dl = os.environ.get("LARP_HYGIENE_DENYLIST", "").strip()
    if env_dl:
        denylist_paths.extend(p for p in env_dl.split(os.pathsep) if p)

    extra = load_denylist(denylist_paths)
    personal_rx = _compile_or(GENERIC_PERSONAL_PATTERNS + extra["personal_paths"])
    public_doc_rx = _compile_or(extra["public_doc_forbidden"])
    binary_rx = _compile_or(GENERIC_BINARY_PATTERNS + extra["binary_leaks"])

    errors = scan_repo(
        REPO_ROOT,
        strict_dxil=args.strict_dxil,
        personal_rx=personal_rx,
        public_doc_rx=public_doc_rx,
    )
    for d in args.scan_dir:
        errors.extend(scan_dir(pathlib.Path(d)))
    for b in args.binary:
        errors.extend(scan_binary(pathlib.Path(b), binary_rx))

    if errors:
        print(f"FAIL: {len(errors)} release-hygiene issue(s):")
        for e in errors:
            print(" ", e)
        return 1

    print(f"PASS: release-hygiene check clean (pending DXIL debt={len(DXIL_PENDING_DEBT)})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

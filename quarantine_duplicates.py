"""Quarantine exact duplicate images outside the active dataset.

The script is deliberately conservative: it never deletes a file.  Within a
same-label duplicate group it keeps one copy using test > validation > train;
when a byte-identical image has conflicting labels, every copy is quarantined
for manual labelling review.  Use --dry-run to inspect the plan first.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from collections import Counter, defaultdict
from pathlib import Path


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SPLIT_PRIORITY = {"test": 0, "validation": 1, "train": 2}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(65_536), b""):
            digest.update(block)
    return digest.hexdigest()


def collect_groups(dataset_root: Path) -> dict[str, list[Path]]:
    groups: dict[str, list[Path]] = defaultdict(list)
    for path in dataset_root.rglob("*"):
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
            groups[sha256_file(path)].append(path)
    return groups


def build_plan(dataset_root: Path) -> tuple[list[tuple[Path, str]], int, int]:
    moves: list[tuple[Path, str]] = []
    same_label_groups = 0
    conflict_groups = 0

    for paths in collect_groups(dataset_root).values():
        if len(paths) < 2:
            continue
        labels = {path.parts[-2] for path in paths}
        if len(labels) > 1:
            conflict_groups += 1
            moves.extend((path, "label_conflict") for path in paths)
            continue

        same_label_groups += 1
        ordered = sorted(
            paths,
            key=lambda path: (SPLIT_PRIORITY[path.parts[-3]], str(path).lower()),
        )
        moves.extend((path, "redundant_duplicate") for path in ordered[1:])

    return moves, same_label_groups, conflict_groups


def destination_for(source: Path, dataset_root: Path, quarantine_root: Path, reason: str) -> Path:
    relative = source.relative_to(dataset_root)
    return quarantine_root / reason / relative


def main() -> None:
    parser = argparse.ArgumentParser(description="Quarantine exact duplicate dataset images without deletion.")
    parser.add_argument("--dataset-dir", default="dataset_large")
    parser.add_argument("--quarantine-dir", default="dataset_large_excluded_duplicates")
    parser.add_argument("--execute", action="store_true", help="Move files. Omitting this flag only reports the plan.")
    args = parser.parse_args()

    dataset_root = Path(args.dataset_dir).resolve()
    quarantine_root = Path(args.quarantine_dir).resolve()
    if not dataset_root.is_dir():
        raise FileNotFoundError(f"Dataset directory does not exist: {dataset_root}")
    if quarantine_root.exists() and any(quarantine_root.iterdir()):
        raise FileExistsError(f"Quarantine directory must be empty: {quarantine_root}")

    plan, same_label_groups, conflict_groups = build_plan(dataset_root)
    summary = {
        "dataset_dir": str(dataset_root),
        "quarantine_dir": str(quarantine_root),
        "mode": "execute" if args.execute else "dry_run",
        "same_label_duplicate_groups": same_label_groups,
        "label_conflict_groups": conflict_groups,
        "files_to_quarantine": len(plan),
        "files_by_reason": dict(Counter(reason for _, reason in plan)),
        "moves": [
            {
                "source": str(source),
                "destination": str(destination_for(source, dataset_root, quarantine_root, reason)),
                "reason": reason,
            }
            for source, reason in plan
        ],
    }

    if args.execute:
        for source, reason in plan:
            destination = destination_for(source, dataset_root, quarantine_root, reason)
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(source), str(destination))
        quarantine_root.mkdir(parents=True, exist_ok=True)
        (quarantine_root / "manifest.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    print(json.dumps({key: value for key, value in summary.items() if key != "moves"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

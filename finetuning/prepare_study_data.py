"""Recreate the published Spider pilot from the reader's own official dataset."""
import argparse
import tempfile
from pathlib import Path

from finetune_lab.data import validate
from finetune_lab.io import read_json, write_json, write_jsonl
from finetune_lab.tasks.text2sql import spider


ROOT = Path(__file__).resolve().parent
IDS = ROOT / "study-data"


def prepare(source, destination):
    metadata = read_json(IDS / "dataset.json")
    original = spider(source)
    splits = {}
    for split in ("train", "test"):
        by_id = {row["id"]: row for row in original[split]}
        ids = read_json(IDS / f"{split}-ids.json")
        if not set(ids).issubset(by_id):
            raise ValueError(f"Spider release does not contain all expected {split} IDs")
        splits[split] = [by_id[id] for id in ids]
        if len(splits[split]) != metadata["counts"][split]:
            raise ValueError(f"Unexpected {split} count")
    destination = destination.resolve()
    if destination.exists():
        raise FileExistsError(f"Dataset already exists: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as temporary:
        staging = Path(temporary) / "data"
        staging.mkdir()
        validate("text2sql", splits, staging)
        for split, rows in splits.items():
            write_jsonl(staging / f"{split}.jsonl", rows)
        write_json(staging / "dataset.json", metadata)
        staging.rename(destination)
    print(f"Prepared {metadata['counts']} at {destination}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spider", required=True, type=Path)
    parser.add_argument("--out", type=Path, default=ROOT / "data/text2sql/spider-pilot")
    arguments = parser.parse_args()
    prepare(arguments.spider, arguments.out)

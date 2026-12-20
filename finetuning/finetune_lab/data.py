import random
import re
import tempfile
from dataclasses import dataclass
from pathlib import Path

from .io import digest, file_digest, read_json, read_jsonl, write_json, write_jsonl
from .tasks import text2sql

SOURCES = {
    "text2sql": ("synthetic", "spider", "bird", "jsonl"),
}


@dataclass(frozen=True)
class Data:
    root: Path
    task: str
    source: str

    @classmethod
    def open(cls, root: Path, task: str):
        if task not in SOURCES:
            raise ValueError(f"Unknown project: {task}")
        metadata = read_json(root / "dataset.json")
        if metadata["task"] != task:
            raise ValueError(f"{root} contains {metadata['task']} data, expected {task}")
        return cls(root.resolve(), task, metadata["source"])

    def split(self, name: str, limit: int = 0, *, seed: int = 3407) -> list[dict]:
        rows = read_jsonl(self.root / f"{name}.jsonl")
        if not rows:
            raise ValueError(f"{self.source} does not provide a {name} split")
        if name == "train" or 0 < limit < len(rows):
            random.Random(seed).shuffle(rows)
        return rows[:limit] if limit else rows

    def fingerprint(self, rows: list[dict]) -> str:
        files = dict.fromkeys(filename for row in rows for filename in row.get("databases", []))
        hashes = {name: file_digest(self.root / name) for name in files}
        return digest({"rows": rows, "databases": hashes})


def bird_rows(path: Path, databases: Path) -> list[dict]:
    schemas = {}
    rows = []
    examples = read_jsonl(path) if path.suffix.lower() == ".jsonl" else read_json(path)
    for index, item in enumerate(examples):
        db_id = item["db_id"]
        if not re.fullmatch(r"[A-Za-z0-9_-]+", db_id):
            raise ValueError(f"Unexpected BIRD database ID: {db_id}")
        database = (databases / db_id / f"{db_id}.sqlite").resolve()
        if db_id not in schemas:
            schemas[db_id] = text2sql.schema_for(database)
        rows.append({
            "id": f"bird-{index}", "bird_index": index, "db_id": db_id,
            "question": item["question"], "evidence": item.get("evidence") or "",
            "query": item["SQL"], "schema": schemas[db_id], "databases": [str(database)],
        })
    return rows


def validate(task: str, splits: dict[str, list[dict]], data_dir: Path) -> None:
    if task not in SOURCES:
        raise ValueError(f"Unknown project: {task}")
    ids = set()
    for name, rows in splits.items():
        for row in rows:
            required = {"id", "question", "db_id", "query", "schema"}
            for field in required:
                if not isinstance(row.get(field), str) or not row[field].strip():
                    raise ValueError(f"{name} row {row.get('id')!r} needs a string field {field!r}")
            if row["id"] in ids:
                raise ValueError(f"Duplicate example ID {row['id']!r}")
            ids.add(row["id"])
            paths = row.get("databases")
            if not isinstance(paths, list) or not paths or not all(
                isinstance(path, str) and (data_dir / path).is_file() for path in paths
            ):
                raise ValueError(f"Missing SQLite files for {row['id']}")
    if not splits["test"]:
        raise ValueError("A benchmark requires held-out test examples")
    train_db = {row["db_id"] for row in splits["train"]}
    test_db = {row["db_id"] for row in splits["test"]}
    if overlap := train_db & test_db:
        raise ValueError(f"Database IDs occur in both splits: {', '.join(sorted(overlap))}")


def prepare(task: str, source: str, destination: Path, input_path: Path | None, databases: Path | None) -> dict:
    if task not in SOURCES:
        raise ValueError(f"Unknown project: {task}")
    if source not in SOURCES[task]:
        raise ValueError(f"{source} is unavailable for {task}")
    if source in {"spider", "bird", "jsonl"} and input_path is None:
        raise ValueError(f"{source} requires --input")
    if source == "bird" and databases is None:
        raise ValueError("bird requires --databases with the SQLite database directory")
    destination = destination.resolve()
    if destination.exists():
        raise ValueError(f"Dataset destination already exists: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".prepare-", dir=destination.parent) as directory:
        staging = Path(directory)
        output = staging / "data"
        output.mkdir()
        if source == "spider":
            splits = text2sql.spider(input_path)
        elif source == "bird":
            splits = {"train": [], "test": bird_rows(input_path, databases)}
        elif source == "jsonl":
            splits = {name: read_jsonl(input_path / f"{name}.jsonl") for name in ("train", "test")}
            for row in splits["train"] + splits["test"]:
                row["databases"] = [str((input_path / file).resolve()) for file in row["databases"]]
        else:
            splits = text2sql.synthetic(output)
        validate(task, splits, output)
        for name, rows in splits.items():
            write_jsonl(output / f"{name}.jsonl", rows)
        metadata = {"task": task, "source": source, "counts": {name: len(rows) for name, rows in splits.items()}}
        write_json(output / "dataset.json", metadata)
        output.rename(destination)
    return metadata

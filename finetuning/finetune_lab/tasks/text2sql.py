import functools
import random
import re
import sqlite3
import time
from collections import Counter
from contextlib import closing
from pathlib import Path

from ..io import read_json

SYSTEM = "Translate the question to SQLite SQL. Return a single read-only query, with no explanation."
TOKEN = re.compile(
    r"""--[^\n]*|/\*[\s\S]*?\*/|'(?:''|[^'])*'|"(?:""|[^"])*"|"""
    r"""\x60(?:\x60\x60|[^\x60])*\x60|\[[^\]]*\]|[A-Za-z_\u0080-\uffff]\w*|\d+(?:\.\d+)?|\S"""
)
FENCE = re.compile(r"\A\s*\x60{3}(?:sql|sqlite)?[ \t]*\r?\n(.*?)\x60{3}\s*\Z", re.IGNORECASE | re.DOTALL)
SQL_TIMEOUT = 0.35
ROW_LIMIT = 20_000
RESULT_LIMIT = 4_000_000
FUNCTIONS = frozenset(
    "abs avg cast char coalesce concat concat_ws count date datetime dense_rank first_value format "
    "floor ceil ceiling glob group_concat hex ifnull iif instr json json_array json_array_length "
    "json_each json_extract json_group_array json_group_object json_object json_quote json_tree "
    "json_type json_valid julianday lag last_value lead length like likelihood "
    "likely lower ltrim max min mod nullif nth_value ntile percent_rank printf rank replace round "
    "pow power row_number rtrim sign sqrt strftime substr substring sum time total trim typeof unhex unicode "
    "unixepoch unlikely upper".split()
)


def prompt(row: dict) -> list[dict]:
    content = f"Schema:\n{row['schema']}\n\nQuestion: {row['question']}"
    if row.get("evidence"):
        content += f"\nEvidence: {row['evidence']}"
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": content}]


def target(row: dict) -> str:
    return row["query"]


def corpus(row: dict) -> str:
    return f"{row['schema']}\n\nQuestion: {row['question']}\n{row['query']}"


def clean(prediction: str) -> str:
    fenced = FENCE.fullmatch(prediction)
    return (fenced[1] if fenced else prediction).strip()


def tokens(query: str) -> list[str]:
    return [
        token if token[0] in "'\"" + "\x60" + "[" else token.lower()
        for token in TOKEN.findall(query)
        if not token.startswith(("--", "/*"))
    ]


def ordered(query: str) -> bool:
    depth = 0
    previous = ""
    for token in tokens(query):
        if token == "(":
            depth += 1
        elif token == ")":
            depth -= 1
        if depth == 0 and previous == "order" and token == "by":
            return True
        previous = token if depth == 0 else ""
    return False


def authorize(action, _name, function, _db, _trigger):
    if action in (sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_RECURSIVE):
        return sqlite3.SQLITE_OK
    if action == sqlite3.SQLITE_FUNCTION and function.lower() in FUNCTIONS:
        return sqlite3.SQLITE_OK
    return sqlite3.SQLITE_DENY


def connect(path: Path):
    return sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True, timeout=0.2)


def verify_query(query: str) -> None:
    if len(query) > 16_384:
        raise ValueError("SQL exceeds the length limit")
    query_tokens = tokens(query)
    if not query_tokens or query_tokens[0] not in {"select", "with"}:
        raise ValueError("Expected a SELECT or WITH query")


def restrict(db: sqlite3.Connection) -> None:
    db.execute("PRAGMA query_only = ON")
    db.execute("PRAGMA trusted_schema = OFF")
    db.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, 1_000_000)
    db.setlimit(sqlite3.SQLITE_LIMIT_ATTACHED, 0)
    deadline = time.monotonic() + SQL_TIMEOUT
    db.set_progress_handler(lambda: int(time.monotonic() > deadline), 1000)
    db.set_authorizer(authorize)


def execute(path: Path, query: str) -> list[tuple]:
    verify_query(query)
    with closing(connect(path)) as db:
        restrict(db)
        result = []
        size = 0
        for record in db.execute(query):
            size += sum(4 * len(value) if isinstance(value, str)
                        else len(value) if isinstance(value, bytes) else 8 for value in record)
            if len(result) >= ROW_LIMIT or size > RESULT_LIMIT:
                raise ValueError("Query result exceeds the size limit")
            result.append(record)
        return result


def is_read_query(path: Path, query: str) -> bool:
    try:
        verify_query(query)
        with closing(connect(path)) as db:
            restrict(db)
            db.execute("EXPLAIN " + query)
    except (sqlite3.Error, ValueError):
        return False
    return True


@functools.lru_cache(maxsize=64)
def reference(path: Path, query: str) -> list[tuple]:
    return execute(path, query)


def comparable_tokens(query: str) -> list[str]:
    sequence = tokens(query)
    if sequence and sequence[-1] == ";":
        sequence.pop()
    return sequence


def score(row: dict, prediction: str, data_dir: Path) -> dict:
    candidate = clean(prediction)
    gold = row["query"]
    result = {
        "normalized_exact_match": comparable_tokens(candidate) == comparable_tokens(gold),
        "execution_accuracy": False,
        "execution_success_rate": False,
    }
    paths = [(data_dir / filename).resolve() for filename in row["databases"]]
    try:
        expected = [reference(path, gold) for path in paths]
    except (sqlite3.Error, ValueError) as error:
        expected = None
        result.update(execution_accuracy=None, reference_error=str(error))
    try:
        actual = [execute(path, candidate) for path in paths]
    except (sqlite3.Error, ValueError) as error:
        return {**result, "prediction_error": str(error)}
    if expected is None:
        return {**result, "execution_success_rate": True}
    pairwise = zip(actual, expected, strict=True)
    match = (
        all(a == b for a, b in pairwise)
        if ordered(gold) else all(Counter(a) == Counter(b) for a, b in pairwise)
    )
    return {**result, "execution_accuracy": match, "execution_success_rate": True}


def reward(result: dict) -> float:
    return float(result["execution_accuracy"] is True)


def rejected(row: dict, data_dir: Path) -> str | None:
    gold = row["query"].rstrip().rstrip(";")
    candidates = (f"SELECT * FROM ({gold}) WHERE 0", "SELECT NULL AS result", "SELECT 0 AS result")
    for candidate in candidates:
        outcome = score(row, candidate, data_dir)
        if outcome["execution_success_rate"] and outcome["execution_accuracy"] is False:
            return candidate
    return None


def schema_for(path: Path) -> str:
    with closing(connect(path)) as db:
        definitions = db.execute(
            "SELECT sql FROM sqlite_schema WHERE type = 'table' "
            "AND name NOT LIKE 'sqlite_%' AND sql IS NOT NULL ORDER BY name"
        )
        return "\n".join(f"{definition.rstrip(';')};" for (definition,) in definitions)


DOMAINS = (
    ("bookshop", "books", "authors", "book", "author"),
    ("cinema", "films", "directors", "film", "director"),
    ("wildlife", "animals", "keepers", "animal", "keeper"),
    ("bakery", "pastries", "bakers", "pastry", "baker"),
    ("garden", "plants", "gardeners", "plant", "gardener"),
    ("music", "albums", "artists", "album", "artist"),
    ("museum", "exhibits", "curators", "exhibit", "curator"),
    ("athletics", "events", "coaches", "event", "coach"),
)


def fixtures(root: Path, domain: tuple[str, ...]) -> tuple[str, list[str]]:
    name, items, owners, _, _ = domain
    schema = (
        f"CREATE TABLE {owners} (id INTEGER PRIMARY KEY, name TEXT NOT NULL, region TEXT NOT NULL);\n"
        f"CREATE TABLE {items} (id INTEGER PRIMARY KEY, title TEXT NOT NULL, "
        f"owner_id INTEGER REFERENCES {owners}(id), score INTEGER NOT NULL, year INTEGER NOT NULL);"
    )
    databases = []
    for variant in range(2):
        relative = f"sqlite/{name}-{variant}.sqlite"
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        rng = random.Random(f"{name}-{variant}")
        with closing(sqlite3.connect(path)) as db, db:
            db.executescript(schema)
            db.executemany(
                f"INSERT INTO {owners} VALUES (?, ?, ?)",
                [(i, f"Person {i}", ("North", "South", "East")[i % 3]) for i in range(1, 10)],
            )
            db.executemany(
                f"INSERT INTO {items} VALUES (?, ?, ?, ?, ?)",
                [(i, f"Entry {i}", rng.randint(1, 9), rng.randint(10, 100), rng.randint(2000, 2025))
                 for i in range(1, 81)],
            )
        databases.append(relative)
    return schema, databases


def synthetic(root: Path) -> dict[str, list[dict]]:
    splits = {"train": [], "test": []}
    for index, domain in enumerate(DOMAINS):
        name, items, owners, item, owner = domain
        schema, databases = fixtures(root, domain)
        split = "train" if index < 6 else "test"
        for example in range(60):
            variant, kind = divmod(example, 6)
            threshold, year, limit = 35 + variant * 5, 2007 + variant, 1 + variant
            question, sql = [
                (f"How many {items} have a score of at least {threshold}?",
                 f"SELECT COUNT(*) FROM {items} WHERE score >= {threshold}"),
                (f"List the titles of {items} from {year}, ordered alphabetically.",
                 f"SELECT title FROM {items} WHERE year = {year} ORDER BY title"),
                (f"Show the top {limit} {item} titles by score. Break ties alphabetically by title.",
                 f"SELECT title FROM {items} ORDER BY score DESC, title ASC LIMIT {limit}"),
                (f"For each {owner}, return their name and count of {items} with score above {threshold}; include only those with matches.",
                 f"SELECT o.name, COUNT(*) FROM {owners} AS o JOIN {items} AS i ON o.id = i.owner_id "
                 f"WHERE i.score > {threshold} GROUP BY o.id, o.name"),
                (f"What is the average score of {items} from year {year} onward?",
                 f"SELECT AVG(score) FROM {items} WHERE year >= {year}"),
                (f"Find the names of {owners} with a {item} from {year} scoring at least {threshold}. Return each name once.",
                 f"SELECT DISTINCT o.name FROM {owners} AS o JOIN {items} AS i ON o.id = i.owner_id "
                 f"WHERE i.year = {year} AND i.score >= {threshold}"),
            ][kind]
            splits[split].append({
                "id": f"{name}-{example:02}", "db_id": name, "schema": schema,
                "databases": databases, "question": question, "query": sql,
            })
    return splits


def spider(root: Path) -> dict[str, list[dict]]:
    root = root.resolve()
    splits = {}
    schemas = {}
    for split, filename in (("train", "train_spider.json"), ("test", "dev.json")):
        rows = []
        for index, item in enumerate(read_json(root / filename)):
            db_id = item["db_id"]
            if not re.fullmatch(r"[A-Za-z0-9_-]+", db_id):
                raise ValueError(f"Unexpected Spider database ID: {db_id}")
            database = root / "database" / db_id / f"{db_id}.sqlite"
            if db_id not in schemas:
                schemas[db_id] = schema_for(database)
            rows.append({
                "id": f"spider-{split}-{index}", "db_id": db_id, "schema": schemas[db_id],
                "databases": [str(database)], "question": item["question"], "query": item["query"],
            })
        splits[split] = rows
    return splits

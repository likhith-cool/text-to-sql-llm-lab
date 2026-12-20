"""Read-only, bounded SQLite comparison using the previous lab's grading rules."""
import re
import sqlite3
import time
from collections import Counter
from contextlib import closing
from pathlib import Path

TOKEN = re.compile(r"""--[^\n]*|/\*[\s\S]*?\*/|'(?:''|[^'])*'|"(?:""|[^"])*"|`(?:``|[^`])*`|\[[^\]]*\]|[A-Za-z_\u0080-\uffff]\w*|\d+(?:\.\d+)?|\S""")
FENCE = re.compile(r"\A\s*`{3}(?:sql|sqlite)?[ \t]*\r?\n(.*?)`{3}\s*\Z", re.IGNORECASE|re.DOTALL)
FUNCTIONS = frozenset("abs avg cast char coalesce concat concat_ws count date datetime dense_rank first_value format floor ceil ceiling glob group_concat hex ifnull iif instr json json_array json_array_length json_each json_extract json_group_array json_group_object json_object json_quote json_tree json_type json_valid julianday lag last_value lead length like likelihood likely lower ltrim max min mod nullif nth_value ntile percent_rank printf rank replace round pow power row_number rtrim sign sqrt strftime substr substring sum time total trim typeof unhex unicode unixepoch unlikely upper".split())


def clean(query):
    match = FENCE.fullmatch(query)
    return (match[1] if match else query).strip()


def tokens(query):
    return [token if token[0] in "'\"`[" else token.lower() for token in TOKEN.findall(query) if not token.startswith(("--", "/*"))]


def ordered(query):
    depth = 0
    previous = ""
    for token in tokens(query):
        if token == "(": depth += 1
        elif token == ")": depth -= 1
        if depth == 0 and previous == "order" and token == "by": return True
        previous = token if depth == 0 else ""
    return False


def authorize(action, name, function, db, trigger):
    if action in (sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_RECURSIVE): return sqlite3.SQLITE_OK
    if action == sqlite3.SQLITE_FUNCTION and function and function.lower() in FUNCTIONS: return sqlite3.SQLITE_OK
    return sqlite3.SQLITE_DENY


def execute(database: Path, query: str, timeout=.35):
    query = clean(query)
    lexical = tokens(query)
    if len(query)>16384 or not lexical or lexical[0] not in {"select","with"}:
        raise ValueError("Expected one bounded SELECT or WITH query")
    with closing(sqlite3.connect(database.resolve().as_uri()+"?mode=ro",uri=True,timeout=.2)) as connection:
        connection.execute("PRAGMA query_only=ON")
        connection.execute("PRAGMA trusted_schema=OFF")
        connection.setlimit(sqlite3.SQLITE_LIMIT_LENGTH,1_000_000)
        connection.setlimit(sqlite3.SQLITE_LIMIT_ATTACHED,0)
        deadline=time.monotonic()+timeout
        connection.set_progress_handler(lambda: int(time.monotonic()>deadline),1000)
        connection.set_authorizer(authorize)
        rows=[];size=0
        for row in connection.execute(query):
            size+=sum(4*len(v) if isinstance(v,str) else len(v) if isinstance(v,bytes) else 8 for v in row)
            if len(rows)>=20_000 or size>4_000_000:raise ValueError("Result exceeds size bound")
            rows.append(row)
        return rows


def normalized(query):
    result=tokens(clean(query))
    if result and result[-1]==";":result.pop()
    return result


def score(database, gold, prediction, request_status="ok"):
    result={"execution_accuracy":False,"execution_success":False,"invalid_sql":False,"timeout":False,"reference_error":None,"prediction_error":None,"request_error":request_status!="ok","normalized_exact_match":normalized(gold)==normalized(prediction)}
    try:expected=execute(database,gold)
    except (sqlite3.Error,ValueError) as exc:
        result.update(execution_accuracy=None,reference_error=str(exc));return result
    if request_status!="ok":return result
    try:actual=execute(database,prediction)
    except (sqlite3.Error,ValueError) as exc:
        timed_out=getattr(exc,"sqlite_errorcode",None)==sqlite3.SQLITE_INTERRUPT or "interrupted" in str(exc).lower()
        result.update(timeout=timed_out,invalid_sql=not timed_out,prediction_error=str(exc));return result
    result.update(execution_success=True,execution_accuracy=actual==expected if ordered(gold) else Counter(actual)==Counter(expected))
    return result

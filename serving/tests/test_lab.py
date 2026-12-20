import sqlite3
from pathlib import Path

from bench.loadgen import percentile, workload_order, summarize
from eval.exec_accuracy import score, ordered
from llm_lab.engines import capacity


def test_execution_results_preserve_duplicates_and_order(tmp_path):
    database = tmp_path / "test.sqlite"
    with sqlite3.connect(database) as connection:
        connection.executescript("CREATE TABLE items (id INTEGER); INSERT INTO items VALUES (1),(2),(2);")
    assert score(database, "SELECT id FROM items", "SELECT id FROM items ORDER BY id DESC")["execution_accuracy"]
    assert not score(database, "SELECT id FROM items", "SELECT DISTINCT id FROM items")["execution_accuracy"]
    assert not score(database, "SELECT id FROM items ORDER BY id", "SELECT id FROM items ORDER BY id DESC")["execution_accuracy"]
    assert score(database, "SELECT id FROM items", "DELETE FROM items")["invalid_sql"]
    assert not ordered("SELECT id FROM (SELECT id FROM items ORDER BY id)")


def test_workload_order_is_reproducible_and_schema_grouped():
    data = [{"id":i,"db_id":str(i % 3)} for i in range(12)]
    for workload in ("W1", "W2"):
        first = workload_order(data, workload, 30, 3407)
        assert first == workload_order(data, workload, 30, 3407)
        assert len(first) == 30
    grouped = workload_order(data, "W2", 12, 3407)
    assert sum(a["db_id"] != b["db_id"] for a,b in zip(grouped,grouped[1:])) == 2


def test_latency_percentile_and_sglang_capacity():
    assert percentile([1,2,3], .5) == 2
    assert percentile([], .95) is None
    assert capacity("max_total_num_tokens=15828, chunked_prefill_size=1024")[0] == 15828
    assert capacity("GPU KV cache size: 17,280 tokens")[0] == 17280

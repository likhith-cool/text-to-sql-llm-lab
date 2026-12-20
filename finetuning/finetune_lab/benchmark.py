import csv
import io
import os
import statistics
import tempfile
import time
from dataclasses import asdict
from pathlib import Path

from .config import EXPERIMENTS, Settings
from .data import Data
from .io import digest, read_json, read_jsonl, write_json, write_jsonl, write_text
from .models import chat_ids, load, package_versions, peak_mib, peak_reserved_mib
from .tasks import text2sql

METRICS = {
    "text2sql": ("execution_accuracy", "execution_success_rate", "normalized_exact_match"),
}


def score_predictions(task_name: str, data: Data, rows: list[dict], predictions: list[dict]) -> tuple:
    """Execute held-out candidate and gold SQL, then aggregate score and timing metrics."""
    if task_name not in METRICS:
        raise ValueError(f"Unknown project: {task_name}")
    by_id = {row["id"]: row for row in predictions}
    if len(by_id) != len(predictions):
        raise ValueError("Predictions contain duplicate IDs")
    if missing := {row["id"] for row in rows} - by_id.keys():
        raise ValueError(f"Missing {len(missing)} predictions. First missing ID: {min(missing)}")
    details = []
    for row in rows:
        pred = by_id[row["id"]]
        metrics = text2sql.score(row, pred["prediction"], data.root)
        details.append({**pred, **metrics})
    summary = {}
    for metric in METRICS[task_name]:
        values = [row[metric] for row in details if row[metric] is not None]
        summary[metric] = round(statistics.mean(values), 6) if values else None
        summary[f"{metric}_n"] = len(values)
    times = [row["latency_ms"] for row in details if row.get("latency_ms") is not None]
    total_tokens = sum(row.get("output_tokens") or 0 for row in details)
    summary.update(
        examples=len(rows),
        reference_errors=sum("reference_error" in row for row in details),
        over_context=sum(row.get("status") == "over_context" for row in details),
        token_limit_hits=sum(row.get("status") == "token_limit" for row in details),
        mean_latency_ms=round(statistics.mean(times), 2) if times else None,
        median_latency_ms=round(statistics.median(times), 2) if times else None,
        p95_latency_ms=round(statistics.quantiles(times, n=100, method="inclusive")[94], 2)
        if len(times) > 1 else (round(times[0], 2) if times else None),
        tokens_per_second=round(total_tokens * 1000 / sum(times), 2) if times and sum(times) else None,
    )
    return summary, details


def generate(settings, seed, weights, checkpoint, rows, context):
    """Generate one SQL query per example with deterministic greedy decoding."""
    model, tokenizer, torch = load(
        settings, weights, seed, training=False, checkpoint=checkpoint, context=context
    )
    predictions = []
    torch.cuda.reset_peak_memory_stats()
    warmed_up = False
    with torch.inference_mode():
        for row in rows:
            ids = chat_ids(tokenizer, text2sql.prompt(row), generating=True)
            if len(ids) + settings.max_new_tokens > context:
                predictions.append({"id": row["id"], "prediction": "", "status": "over_context",
                                    "prompt_tokens": len(ids)})
                continue
            inputs = torch.tensor([ids], device=model.device)
            generation = {
                "input_ids": inputs, "attention_mask": torch.ones_like(inputs),
                "do_sample": False, "max_new_tokens": settings.max_new_tokens,
                "pad_token_id": tokenizer.pad_token_id or tokenizer.eos_token_id, "use_cache": True,
            }
            if not warmed_up:
                model.generate(**{**generation, "max_new_tokens": 1})
                warmed_up = True
            torch.cuda.synchronize()
            started = time.perf_counter()
            output = model.generate(**generation)[0, len(ids):]
            torch.cuda.synchronize()
            elapsed = (time.perf_counter() - started) * 1000
            count = output.numel()
            eos = model.generation_config.eos_token_id
            eos_ids = set(eos if isinstance(eos, (list, tuple)) else [eos])
            capped = count == settings.max_new_tokens and output[-1].item() not in eos_ids
            predictions.append({
                "id": row["id"], "prediction": tokenizer.decode(output, skip_special_tokens=True),
                "latency_ms": round(elapsed, 3), "prompt_tokens": len(ids), "output_tokens": count,
                "status": "token_limit" if capped else "generated",
            })
            if len(predictions) % 25 == 0:
                print(f"Generated {len(predictions)}/{len(rows)}", flush=True)
    return predictions, {"peak_inference_mib": peak_mib(torch),
                         "peak_inference_reserved_mib": peak_reserved_mib(torch),
                         "gpu": torch.cuda.get_device_name()}


def save_evaluation(destination, identity, predictions, metrics, details, training=None):
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent, prefix=".eval-") as temp:
        staging = Path(temp) / "result"
        staging.mkdir()
        write_jsonl(staging / "predictions.jsonl", predictions)
        write_jsonl(staging / "details.jsonl", details)
        result = {**identity, **metrics, "training": training}
        write_json(staging / "metrics.json", result)
        os.rename(staging, destination)
    return result


def evaluate(settings: Settings, data: Data, seed: int, name: str, root: Path, context: int, inference: str):
    """Evaluate a pretrained baseline or a saved fine-tuned checkpoint."""
    spec = EXPERIMENTS[name]
    rows = data.split("test", settings.budget.eval_limit)
    training = None
    checkpoint = None
    if spec.objective != "baseline":
        training = read_json(root / name / "train.json")
        configuration = training["configuration"]
        if configuration["settings"] != asdict(settings) or configuration["seed"] != seed:
            raise ValueError("The trained checkpoint uses different settings or a different seed")
        checkpoint = root / name / "model"
        if not checkpoint.is_dir():
            raise ValueError(f"Missing model artifact at {checkpoint}")
    weights = spec.weights if inference == "native" or spec.weights == "full" else "bf16"
    dataset_id = data.fingerprint(rows)
    protocol = {
        "task": settings.task, "dataset": data.source, "dataset_id": dataset_id, "context": context,
        "max_new_tokens": settings.max_new_tokens, "decoding": "greedy", "inference": inference,
        "model": settings.model, "revision": settings.revision, "packages": package_versions(),
    }
    identity = {
        "experiment": name, "seed": seed, "benchmark_id": digest(protocol), **protocol,
        "weights": weights, "train_signature": training["signature"] if training else None,
    }
    destination = root / name / "evaluations" / f"{data.source}-{identity['benchmark_id'][:12]}"
    if destination.exists():
        result = read_json(destination / "metrics.json")
        if any(result[key] != value for key, value in identity.items()):
            raise ValueError(f"Conflicting existing evaluation: {destination}")
        return destination, result
    predictions, runtime_metrics = generate(settings, seed, weights, checkpoint, rows, context)
    metrics, details = score_predictions(settings.task, data, rows, predictions)
    return destination, save_evaluation(destination, identity, predictions, {**metrics, **runtime_metrics}, details, training)


def replay(settings, data, label, destination, *, predictions_path=None, mock=False):
    rows = data.split("test", settings.budget.eval_limit)
    if predictions_path:
        predictions = read_jsonl(predictions_path)
    else:
        predictions = [
            {"id": row["id"], "prediction": "" if mock and index % 3 == 0 else text2sql.target(row)}
            for index, row in enumerate(rows)
        ]
    mode = "fixture" if not predictions_path else "replay"
    protocol = {"task": settings.task, "dataset": data.source, "dataset_id": data.fingerprint(rows),
                "inference": mode, "seed": None}
    identity = {**protocol, "experiment": label, "benchmark_id": digest(protocol)}
    metrics, details = score_predictions(settings.task, data, rows, predictions)
    return save_evaluation(destination, identity, predictions, metrics, details)


def report(root: Path, out: Path, benchmark_id: str | None = None) -> int:
    results = [read_json(path) for path in root.rglob("metrics.json")]
    results = [result for result in results if result.get("task") == "text2sql"]
    if benchmark_id:
        results = [result for result in results if result["benchmark_id"].startswith(benchmark_id)]
    if not results:
        raise ValueError(f"No matching metrics.json files under {root}")
    fields = (
        "benchmark_id", "task", "dataset", "inference", "model", "experiment", "seed", "weights",
        "examples", "execution_accuracy", "execution_accuracy_n", "execution_success_rate", "normalized_exact_match",
        "reference_errors", "over_context", "token_limit_hits",
        "mean_latency_ms", "median_latency_ms", "p95_latency_ms", "tokens_per_second", "peak_inference_mib",
        "peak_inference_reserved_mib", "train_records", "optimizer_steps", "train_seconds", "peak_train_mib",
        "peak_train_reserved_mib", "pipeline_seconds",
        "pipeline_peak_mib", "trainable_parameters", "checkpoint_mib", "gpu",
    )
    table = []
    for result in results:
        training = result.get("training") or {}
        table.append({key: result.get(key, training.get(key)) for key in fields})
    table.sort(key=lambda item: (item["benchmark_id"], item["experiment"], item["seed"] or 0))
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=fields)
    writer.writeheader()
    writer.writerows(table)
    write_text(out.with_suffix(".csv"), buffer.getvalue())
    write_json(out.with_suffix(".json"), table)
    return len(table)


def export_bird(data: Data, predictions_path: Path, destination: Path) -> int:
    if data.source != "bird":
        raise ValueError("Use a BIRD Mini-Dev dataset prepared with --source bird")
    rows = data.split("test")
    predictions = read_jsonl(predictions_path)
    by_id = {row["id"]: row["prediction"] for row in predictions}
    expected = {row["id"] for row in rows}
    if len(by_id) != len(predictions) or set(by_id) != expected:
        raise ValueError("Export needs one prediction per BIRD row. Evaluate with the full benchmark profile.")
    separator = "\t----- bird -----\t"
    payload = {}
    for row in rows:
        candidate = text2sql.clean(by_id[row["id"]])
        if separator in candidate or not text2sql.is_read_query(data.root / row["databases"][0], candidate):
            candidate = "INVALID_SQL"
        payload[str(row["bird_index"])] = candidate + separator + row["db_id"]
    write_json(destination, payload)
    return len(payload)

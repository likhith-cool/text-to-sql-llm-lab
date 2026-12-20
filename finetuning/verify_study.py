"""Replay the real saved SQL predictions on the exact held-out study sample."""

from finetune_lab.benchmark import score_predictions
from finetune_lab.data import Data
from finetune_lab.io import read_json, read_jsonl, write_json
from report_study import collect
from study import DATA, ROOT, STUDY


def main():
    comparison, preflight = collect()
    data = Data.open(DATA, "text2sql")
    questions = data.split("test", preflight["eval_count"])
    dataset_id = data.fingerprint(questions)
    if dataset_id != preflight["eval_fingerprint"]:
        raise ValueError("The held-out SQL questions or database contents changed")

    # Deduplicate common-BF16 rows that reuse a native BF16 evaluation.
    files = sorted({row[key] for row in comparison for key in ("native_metrics_file", "bf16_metrics_file") if row[key]})
    verified = []
    for filename in files:
        path = ROOT / filename
        stored = read_json(path)
        predictions = read_jsonl(path.parent / "predictions.jsonl")
        actual, _ = score_predictions("text2sql", data, questions, predictions)
        fields = ("execution_accuracy", "execution_success_rate", "normalized_exact_match", "execution_accuracy_n", "examples", "reference_errors", "over_context", "mean_latency_ms", "p95_latency_ms", "tokens_per_second")
        for field in fields:
            if actual[field] != stored[field]:
                raise ValueError(f"Metric mismatch in {filename}: {field}: {actual[field]} != {stored[field]}")
        verified.append({"metrics_file": filename, "execution_accuracy": actual["execution_accuracy"], "examples": actual["examples"]})

    reward_methods = {"grpo", "dapo", "gspo"}
    for row in comparison:
        if row["method"] in reward_methods and row["native_status"] == "completed" and not row["rollout_padding_guard"]:
            raise ValueError(f"The report still includes a legacy rollout for {row['model_size']} {row['method']}")
    output = STUDY / "verification.json"
    write_json(output, {"dataset_id": dataset_id, "verified_evaluations": len(verified), "evaluations": verified})
    print(f"Verified {len(verified)} saved evaluations against {len(questions)} held-out SQLite questions.")
    print(output)


if __name__ == "__main__":
    main()

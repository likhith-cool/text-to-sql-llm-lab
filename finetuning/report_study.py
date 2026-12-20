"""Join real SQL evaluation artifacts for the two-model study and write CSV/PDF."""

from __future__ import annotations

import csv
from datetime import datetime
from pathlib import Path
from statistics import mean

from finetune_lab.config import EXPERIMENTS, Settings
from finetune_lab.io import read_json, read_jsonl, write_json
from study import CONTEXT, MODELS, ROOT, SEED, STAGES, STUDY, method_runs


METHODS = [name for _, names in STAGES for name in names]
TRAIN_METRICS = (
    "selected_questions", "train_records", "optimizer_steps", "trainable_parameters",
    "train_seconds", "pipeline_seconds", "peak_train_mib", "peak_train_reserved_mib",
    "pipeline_peak_mib", "checkpoint_mib",
)
EVAL_METRICS = (
    "examples", "execution_accuracy", "execution_accuracy_n", "execution_success_rate",
    "normalized_exact_match", "reference_errors", "over_context", "token_limit_hits",
    "mean_latency_ms", "median_latency_ms", "p95_latency_ms", "tokens_per_second",
    "peak_inference_mib", "peak_inference_reserved_mib",
)


def percent(value):
    return round(100 * value, 2) if value is not None else None


def delta(after, before):
    return round(after - before, 2) if after is not None and before is not None else None


def ratio(after, before):
    return round(after / before, 3) if after is not None and before else None


def accuracy_delta(after, before):
    """Compute percentage-point changes before rounding the displayed percentages."""
    return round(100 * (after - before), 2) if after is not None and before is not None else None


def evaluation(run, settings, expected_dataset, method, inference):
    """Only accept the exact held-out sample, context, checkpoint and precision."""
    candidates = []
    for path in (run / "evaluations").glob("*/metrics.json"):
        result = read_json(path)
        if (result.get("dataset_id") == expected_dataset and result.get("model") == settings.model
                and result.get("revision") == settings.revision and result.get("seed") == SEED
                and result.get("context") == CONTEXT and result.get("max_new_tokens") == settings.max_new_tokens
                and result.get("decoding") == "greedy" and result.get("inference") == inference
                and result.get("experiment") == method):
            candidates.append((path, result))
    if len(candidates) > 1:
        raise ValueError(f"Multiple matching evaluations for {run}, {inference}: {candidates}")
    return candidates[0] if candidates else (None, {})


def training_diagnostics(run):
    history_path = run / "trainer_history.json"
    history = read_json(history_path) if history_path.is_file() else []

    def average(key):
        values = [row[key] for row in history if isinstance(row.get(key), (int, float))]
        return mean(values) if values else None

    summary = next((row for row in reversed(history) if "train_loss" in row), {})
    gradients = [row["grad_norm"] for row in history if isinstance(row.get("grad_norm"), (int, float))]
    return {
        "reported_train_loss": summary.get("train_loss"),
        "reported_total_flos": summary.get("total_flos"),
        "reported_train_samples_per_second": summary.get("train_samples_per_second"),
        "reported_train_steps_per_second": summary.get("train_steps_per_second"),
        "nonzero_gradient_steps": sum(value > 0 for value in gradients) if gradients else None,
        "mean_rollout_reward": average("reward"),
        "mean_zero_std_reward_group_fraction": average("frac_reward_zero_std"),
        "mean_preference_accuracy": average("rewards/accuracies"),
        "mean_preference_reward_margin": average("rewards/margins"),
    }


def collect():
    preflight = read_json(MODELS["0.5b"][1] / "preflight.json")
    dataset_id = preflight["eval_fingerprint"]
    expected_train = preflight["train_fingerprint"]
    rows = []
    for label, (config, runs) in MODELS.items():
        settings = Settings.load("text2sql", "smoke", config)
        journal_file = STUDY / f"{label}-status.json"
        journal = read_json(journal_file) if journal_file.exists() else {}
        by_method = {}
        for method in METHODS:
            spec = EXPERIMENTS[method]
            preferred = method_runs(label, method) / f"seed-{SEED}" / method
            run = preferred if preferred.exists() else runs / f"seed-{SEED}" / method
            training = read_json(run / "train.json") if (run / "train.json").is_file() else {}
            if training and training["configuration"]["training_data"] != expected_train:
                raise ValueError(f"Training sample differs: {run}")
            native_path, native = evaluation(run, settings, dataset_id, method, "native")
            controlled_path, controlled = evaluation(run, settings, dataset_id, method, "bf16")
            if method in {"base", "sft-full", "sft-lora"} and not controlled:
                controlled_path, controlled = native_path, native
            native_status = "completed" if native else journal.get(method, {}).get("native", {}).get("status", "pending")
            train_status = "baseline" if spec.objective == "baseline" else ("completed" if training else journal.get(method, {}).get("train", {}).get("status", "pending"))
            if not native and native_status == "completed":
                native_status = "rerun_required"
            if not training and train_status == "completed":
                train_status = "rerun_required"
            if native_status == "pending" and train_status in {"infeasible_vram", "out_of_memory", "failed", "blocked_parent"}:
                native_status = "unavailable"
            if controlled:
                bf16_status = "completed"
            elif method in {"base-4bit", "base-8bit"}:
                bf16_status = "shared_base"
            elif train_status in {"infeasible_vram", "out_of_memory", "failed", "blocked_parent"}:
                bf16_status = "unavailable"
            else:
                bf16_status = journal.get(method, {}).get("bf16", {}).get("status", "pending")
            status_details = journal.get(method, {})
            record = {
                "model_size": label, "model": settings.model, "revision": settings.revision,
                "method": method, "objective": spec.objective, "native_weights": spec.weights,
                "parent": spec.parent, "training_status": train_status, "native_status": native_status,
                "bf16_status": bf16_status,
                "train_context": settings.max_length, "eval_context": CONTEXT, "dataset_id": dataset_id,
                "train_manifest": str((run / "train.json").relative_to(ROOT)) if training else None,
                "native_metrics_file": str(native_path.relative_to(ROOT)) if native_path else None,
                "bf16_metrics_file": str(controlled_path.relative_to(ROOT)) if controlled_path else None,
            }
            record.update({key: training.get(key) for key in TRAIN_METRICS})
            record["precompute_reference_log_probs"] = training.get("configuration", {}).get("precompute_reference_log_probs", False) if training else None
            record["rollout_padding_side"] = training.get("configuration", {}).get("rollout_padding_side", "legacy") if spec.objective in {"grpo", "dapo", "gspo"} and training else None
            record["rollout_padding_guard"] = training.get("configuration", {}).get("rollout_padding_guard", False) if spec.objective in {"grpo", "dapo", "gspo"} and training else None
            record.update(training_diagnostics(run))
            for mode, result, path in (("native", native, native_path), ("bf16", controlled, controlled_path)):
                record.update({f"{mode}_{key}": result.get(key) for key in EVAL_METRICS})
                accuracy = result.get("execution_accuracy")
                denominator = result.get("execution_accuracy_n")
                record[f"{mode}_accuracy_pct"] = percent(accuracy)
                record[f"{mode}_correct"] = round(accuracy * denominator) if accuracy is not None and denominator else None
                predictions = read_jsonl(path.parent / "predictions.jsonl") if path else []
                token_counts = [row["output_tokens"] for row in predictions if row.get("output_tokens") is not None]
                times = [row["latency_ms"] for row in predictions if row.get("latency_ms") is not None]
                record[f"{mode}_mean_output_tokens"] = mean(token_counts) if token_counts else None
                record[f"{mode}_total_generation_seconds"] = sum(times) / 1000 if times else None
            for phase in ("train", "native", "bf16"):
                status = status_details.get(phase, {})
                record[f"{phase}_log"] = status.get("log")
                record[f"{phase}_wall_seconds"] = status.get("wall_seconds")
                error = status.get("error")
                if error:
                    # Preserve the informative final exception, not thousands of progress lines.
                    lines = [line.strip() for line in error.splitlines() if line.strip()]
                    informative = [line for line in lines if "error:" in line.lower() or "out of memory" in line.lower() or "requires" in line.lower()]
                    record[f"{phase}_error"] = (informative or lines)[-1] if lines else error
                else:
                    record[f"{phase}_error"] = None
            if label == "3b" and method == "kto":
                original_log = STUDY / "logs" / "3b" / "kto-train.log"
                record["initial_train_attempt_log"] = str(original_log.relative_to(ROOT)) if original_log.is_file() else None
            else:
                record["initial_train_attempt_log"] = None
            by_method[method] = record
        for method, record in by_method.items():
            base = {"4bit": "base-4bit", "8bit": "base-8bit", "bf16": "base", "full": "base"}[record["native_weights"]]
            baseline = by_method[base]
            parent = by_method[record["parent"] or base]
            before = baseline["native_accuracy_pct"]
            stage = parent["native_accuracy_pct"]
            bf16_stage = by_method[record["parent"] or "base"]["bf16_accuracy_pct"]
            reserved = [value for value in (record["peak_train_reserved_mib"], parent["peak_train_reserved_mib"] if record["parent"] else None) if value is not None]
            record.update(native_baseline=base, native_before_accuracy_pct=before,
                          native_delta_pp=accuracy_delta(record["native_execution_accuracy"], baseline["native_execution_accuracy"]),
                          stage_before_accuracy_pct=stage, stage_delta_pp=accuracy_delta(record["native_execution_accuracy"], parent["native_execution_accuracy"]),
                          bf16_before_accuracy_pct=by_method["base"]["bf16_accuracy_pct"],
                          bf16_delta_pp=accuracy_delta(record["bf16_execution_accuracy"], by_method["base"]["bf16_execution_accuracy"]),
                          bf16_stage_before_accuracy_pct=bf16_stage,
                          bf16_stage_delta_pp=accuracy_delta(record["bf16_execution_accuracy"], by_method[record["parent"] or "base"]["bf16_execution_accuracy"]),
                          native_mean_latency_ratio_vs_baseline=ratio(record["native_mean_latency_ms"], baseline["native_mean_latency_ms"]),
                          native_throughput_ratio_vs_baseline=ratio(record["native_tokens_per_second"], baseline["native_tokens_per_second"]),
                          native_inference_allocated_delta_mib=delta(record["native_peak_inference_mib"], baseline["native_peak_inference_mib"]),
                          pipeline_peak_reserved_mib=max(reserved) if reserved else None)
            rows.append(record)
    return rows, preflight


def save_csv(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def save_tables(rows):
    STUDY.mkdir(parents=True, exist_ok=True)
    save_csv(STUDY / "comparison-detailed.csv", rows)
    paired = []
    index = {(row["model_size"], row["method"]): row for row in rows}
    for method in METHODS:
        small, large = index[("0.5b", method)], index[("3b", method)]
        record = {"method": method, "objective": small["objective"]}
        for label, row in (("0.5b", small), ("3b", large)):
            record.update({f"{label}_{key}": value for key, value in row.items() if key not in {"method", "objective", "model_size"}})
        record["native_3b_minus_0.5b_pp"] = accuracy_delta(large["native_execution_accuracy"], small["native_execution_accuracy"])
        record["bf16_3b_minus_0.5b_pp"] = accuracy_delta(large["bf16_execution_accuracy"], small["bf16_execution_accuracy"])
        paired.append(record)
    save_csv(STUDY / "two-model-comparison.csv", paired)
    write_json(STUDY / "comparison-detailed.json", rows)


def build_pdf(rows, preflight, destination):
    from xml.sax.saxutils import escape

    from reportlab.lib import colors
    from reportlab.lib.enums import TA_CENTER, TA_LEFT
    from reportlab.lib.pagesizes import A4, landscape
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

    index = {(row["model_size"], row["method"]): row for row in rows}
    navy = colors.HexColor("#17334A")
    teal = colors.HexColor("#127C75")
    gray = colors.HexColor("#566675")
    styles = getSampleStyleSheet()
    title = ParagraphStyle("StudyTitle", parent=styles["Title"], fontName="Helvetica-Bold", fontSize=22, leading=26, textColor=navy, alignment=TA_LEFT, spaceAfter=8)
    heading = ParagraphStyle("StudyHeading", parent=styles["Heading2"], fontSize=15, leading=19, textColor=navy, spaceAfter=6)
    body = ParagraphStyle("StudyBody", parent=styles["BodyText"], fontSize=9, leading=13, textColor=gray, spaceAfter=6)
    normal_cell = ParagraphStyle("Cell", fontName="Helvetica", fontSize=8, leading=10, textColor=navy, alignment=TA_CENTER)
    bold_cell = ParagraphStyle("Header", parent=normal_cell, fontName="Helvetica-Bold", textColor=colors.white)
    left_cell = ParagraphStyle("LeftCell", parent=normal_cell, fontName="Helvetica-Bold", alignment=TA_LEFT)
    story = []

    def fmt(value, digits=2):
        return "—" if value is None else (f"{value:,.{digits}f}" if isinstance(value, (int, float)) else str(value))

    def accuracy(row, mode="native"):
        value = row[f"{mode}_accuracy_pct"]
        if value is None:
            return "—"
        return f"{value:.2f}% ({row[f'{mode}_correct']}/{row[f'{mode}_execution_accuracy_n']})"

    def signed(value):
        return "—" if value is None else f"{value:+.2f}"

    def table(headers, values, widths):
        content = [[Paragraph(escape(str(text)), bold_cell) for text in headers]]
        for row in values:
            content.append([Paragraph(escape(str(text)).replace("\n", "<br/>"), left_cell if col == 0 else normal_cell) for col, text in enumerate(row)])
        widget = Table(content, colWidths=widths, repeatRows=1, hAlign="LEFT")
        widget.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), navy), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#EDF3F6")]),
            ("LINEBELOW", (0, 0), (-1, 0), 1.5, teal), ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ("TOPPADDING", (0, 0), (-1, -1), 4), ("GRID", (0, 1), (-1, -1), .24, colors.HexColor("#D6E1E6")),
        ]))
        story.append(widget)

    def intro(page_title, description):
        story.append(Paragraph(page_title, heading))
        story.append(Paragraph(description, body))

    def pair(method):
        return index[("0.5b", method)], index[("3b", method)]

    completed = {label: sum(row["model_size"] == label and row["native_status"] == "completed" for row in rows) for label in MODELS}
    story.append(Paragraph("Text-to-SQL fine-tuning comparison", title))
    story.append(Paragraph(f"Qwen2.5-0.5B-Instruct and Qwen2.5-Coder-3B-Instruct | RTX 5060 Laptop GPU | {datetime.now().strftime('%d %b %Y')}", body))
    story.append(Paragraph(f"Matched Spider pilot: {preflight['train_count']} selected training questions, {preflight['eval_count']} held-out questions, 24 optimizer steps, 2,048-token training context, 1,536-token evaluation context and greedy decoding. Native evaluations completed: 0.5B {completed['0.5b']}/15, 3B {completed['3b']}/15. Accuracy is query execution correctness.", body))
    best_descriptions = []
    for label in MODELS:
        choices = [row for row in rows if row["model_size"] == label and row["native_accuracy_pct"] is not None]
        if choices:
            best = max(choices, key=lambda row: (row["native_accuracy_pct"], -(row["native_peak_inference_mib"] or float("inf"))))
            best_descriptions.append(f"{label}: {best['method']} {accuracy(best)}, {fmt(best['native_peak_inference_mib'], 0)} MiB inference peak")
    story.append(Paragraph("Best observed native results (ties resolved by lower allocated inference memory): " + escape(" | ".join(best_descriptions)) + ".", body))
    comparison = []
    for method in METHODS:
        a, b = pair(method)
        comparison.append([method, fmt(a["native_before_accuracy_pct"]), accuracy(a), signed(a["native_delta_pp"]), signed(a["stage_delta_pp"]), fmt(b["native_before_accuracy_pct"]), accuracy(b), signed(b["native_delta_pp"]), signed(b["stage_delta_pp"]), signed(accuracy_delta(b["native_execution_accuracy"], a["native_execution_accuracy"]))])
    table(["Method", "0.5B base %", "0.5B after", "Base Δ pp", "Stage Δ pp", "3B base %", "3B after", "Base Δ pp", "Stage Δ pp", "3B − 0.5B pp"], comparison, [95,58,99,58,60,58,99,58,60,75])
    story.append(Spacer(1, 6))
    story.append(Paragraph("Base comparisons use the corresponding pretrained precision. Stage comparisons use the immediate parent adapter for CPT-SFT, preference methods and reward methods. The models differ in both size and code specialization. A dash means a result is unavailable.", body))

    story.append(PageBreak())
    intro("Training memory, duration and storage", "Allocated and reserved memory are PyTorch peak measurements in MiB. Stage time covers the individual training run. Pipeline time includes the required parent stages.")
    values = []
    for method in METHODS:
        a, b = pair(method)
        values.append([method, fmt(a["peak_train_mib"],1)+" / "+fmt(a["peak_train_reserved_mib"],1), fmt(a["train_seconds"],1), fmt(a["pipeline_seconds"],1), fmt(a["checkpoint_mib"],1), fmt(b["peak_train_mib"],1)+" / "+fmt(b["peak_train_reserved_mib"],1), fmt(b["train_seconds"],1), fmt(b["pipeline_seconds"],1), fmt(b["checkpoint_mib"],1), b["training_status"].replace("_"," ")])
    table(["Method", "0.5B alloc / reserved", "0.5B sec", "0.5B pipeline sec", "0.5B checkpoint", "3B alloc / reserved", "3B sec", "3B pipeline sec", "3B checkpoint", "3B training status"], values, [85,90,56,75,70,90,56,75,70,98])
    story.append(Spacer(1, 6))
    story.append(Paragraph("The 3B study uses a 7,700 MiB PyTorch allocator cap. Full-parameter 3B BF16 tuning requires roughly 12 GB for parameters and gradients alone, so that experiment is marked infeasible on the 8 GB GPU. The earlier 0.5B experiments used their recorded native memory configuration.", body))

    story.append(PageBreak())
    intro("Parameter efficiency and training budget", "Trainable parameter counts are actual model measurements. Records can differ from selected questions for individually labeled preferences. The pipeline memory peak includes required parent stages.")
    values = []
    for method in METHODS:
        a, b = pair(method)
        values.append([method, fmt(a["train_records"],0), fmt(a["optimizer_steps"],0), fmt(a["trainable_parameters"],0), fmt(a["pipeline_peak_mib"],1), fmt(b["train_records"],0), fmt(b["optimizer_steps"],0), fmt(b["trainable_parameters"],0), fmt(b["pipeline_peak_mib"],1)])
    table(["Method", "0.5B records", "0.5B steps", "0.5B trainable params", "0.5B pipeline peak MiB", "3B records", "3B steps", "3B trainable params", "3B pipeline peak MiB"], values, [90,67,65,110,100,67,65,110,100])

    story.append(PageBreak())
    intro("Learning signals from preference and reward training", "These are trainer diagnostics, rather than held-out accuracy. Loss and rewards depend on the objective. A higher zero-variance group fraction means less relative reward signal in the sampled groups.")
    values = []
    for method in ("dpo", "orpo", "kto", "grpo", "dapo", "gspo"):
        a, b = pair(method)
        values.append([method, fmt(a["nonzero_gradient_steps"],0), fmt(a["mean_rollout_reward"],3), fmt(percent(a["mean_zero_std_reward_group_fraction"])), fmt(percent(a["mean_preference_accuracy"])), fmt(b["nonzero_gradient_steps"],0), fmt(b["mean_rollout_reward"],3), fmt(percent(b["mean_zero_std_reward_group_fraction"])), fmt(percent(b["mean_preference_accuracy"]))])
    table(["Method", "0.5B nonzero grad steps", "0.5B rollout reward", "0.5B tied groups %", "0.5B pref acc %", "3B nonzero grad steps", "3B rollout reward", "3B tied groups %", "3B pref acc %"], values, [78,86,86,86,86,86,86,86,86])
    story.append(Spacer(1, 6))
    story.append(Paragraph("Group reward uses SQL execution equivalence (0 or 1). Preference accuracy is a trainer-provided diagnostic for pairwise losses. The detailed CSV also carries reported training loss, samples/second, steps/second, reward margin and TRL's FLOPs estimate when available. The rollout_padding_side field distinguishes corrected left-padded rollouts from historical attempts. KTO reference precomputation, when used, is recorded separately.", body))

    story.append(PageBreak())
    intro("Native inference latency and throughput", "Mean and p95 latency in milliseconds per question, generated tokens per second, and peak allocated/reserved inference memory in MiB. The same questions and generation budget are used.")
    values = []
    for method in METHODS:
        a, b = pair(method)
        values.append([method, fmt(a["native_mean_latency_ms"],0), fmt(a["native_p95_latency_ms"],0), fmt(a["native_tokens_per_second"],1), fmt(a["native_peak_inference_mib"],0)+" / "+fmt(a["native_peak_inference_reserved_mib"],0), fmt(b["native_mean_latency_ms"],0), fmt(b["native_p95_latency_ms"],0), fmt(b["native_tokens_per_second"],1), fmt(b["native_peak_inference_mib"],0)+" / "+fmt(b["native_peak_inference_reserved_mib"],0)])
    table(["Method", "0.5B mean ms", "0.5B p95 ms", "0.5B tok/s", "0.5B peak MiB", "3B mean ms", "3B p95 ms", "3B tok/s", "3B peak MiB"], values, [95,76,76,76,100,76,76,76,100])

    story.append(PageBreak())
    intro("SQL quality and common BF16 evaluation", "Execution success means the query executed; normalized exact match compares SQL text. Common BF16 inference controls the deployment precision while retaining the trained adapter. Baseline BF16 is represented by the base row.")
    values = []
    for method in METHODS:
        a, b = pair(method)
        values.append([method, fmt(percent(a["native_execution_success_rate"])), fmt(percent(a["native_normalized_exact_match"])), fmt(percent(b["native_execution_success_rate"])), fmt(percent(b["native_normalized_exact_match"])), accuracy(a,"bf16"), signed(a["bf16_delta_pp"]), accuracy(b,"bf16"), signed(b["bf16_delta_pp"])])
    table(["Method", "0.5B success %", "0.5B exact %", "3B success %", "3B exact %", "0.5B BF16 EX", "Δ pp", "3B BF16 EX", "Δ pp"], values, [90,75,75,75,75,105,60,105,60])

    story.append(PageBreak())
    intro("Run coverage and hardware feasibility", "Training, native inference and common BF16 statuses are shown separately. All unavailable metrics remain blank in the CSV. Failed attempts have individual logs in the study directory.")
    values = []
    for method in METHODS:
        a, b = pair(method)
        values.append([method, a["training_status"], a["native_status"], a["bf16_status"], b["training_status"].replace("_", " "), b["native_status"].replace("_", " "), b["bf16_status"].replace("_", " ")])
    table(["Method", "0.5B training", "0.5B native", "0.5B BF16", "3B training", "3B native", "3B BF16"], values, [97,105,105,105,120,105,105])
    story.append(Spacer(1, 6))
    story.append(Paragraph("Full experiment metadata, training counts, optimizer steps, trainable parameter counts, model revisions, diagnostic errors and paths to source metrics are in comparison-detailed.csv and two-model-comparison.csv. This is a controlled 48-question Spider pilot; these numbers should be interpreted in that context.", body))
    if index[("3b", "kto")]["training_status"] == "out_of_memory":
        story.append(Paragraph("3B KTO: both the original run and the retry exceeded available memory. The retry successfully precomputed the frozen reference log probabilities, but its first policy update still failed with an allocation error. Both attempt logs are retained.", body))

    def footer(canvas, doc):
        canvas.setStrokeColor(colors.HexColor("#D6E1E6"))
        canvas.line(28, 25, landscape(A4)[0]-28, 25)
        canvas.setFont("Helvetica", 8)
        canvas.setFillColor(gray)
        canvas.drawString(28, 12, "UNSLOTH LOCAL LAB  •  TEXT-TO-SQL STUDY")
        canvas.drawRightString(landscape(A4)[0]-28, 12, f"Page {doc.page}")

    document = SimpleDocTemplate(str(destination), pagesize=landscape(A4), leftMargin=28, rightMargin=28, topMargin=24, bottomMargin=35, title="Text-to-SQL fine-tuning comparison", author="Unsloth local lab")
    document.build(story, onFirstPage=footer, onLaterPages=footer)


def main():
    rows, preflight = collect()
    save_tables(rows)
    path = STUDY / "text-to-sql-model-comparison.pdf"
    build_pdf(rows, preflight, path)
    print(path)
    for label in MODELS:
        print(label, sum(row["model_size"] == label and row["native_status"] == "completed" for row in rows), "native evaluations")


if __name__ == "__main__":
    main()

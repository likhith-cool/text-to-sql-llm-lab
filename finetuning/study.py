"""Run the text-to-SQL learning stages in order, saving metrics after each method.

This is the readable entry point for the two-model study. Existing training and
evaluation artifacts are reused by the normal CLI when their signatures match.
Run each model operation in a fresh Python process to release GPU allocations.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from finetune_lab.config import EXPERIMENTS, POLICY_OBJECTIVES
from finetune_lab.io import read_json, write_json
from finetune_lab.data import Data


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "text2sql" / "spider-pilot"
STUDY = ROOT / "runs" / "text2sql" / "two-model-study"
SEED = 3407
CONTEXT = 1536

# Each method is assessed immediately after its training stage.
STAGES = (
    ("1_pretrained_baselines", ("base-4bit", "base-8bit", "base")),
    ("2_supervised_tuning", ("sft-qlora", "sft-lora8", "sft-lora", "sft-full")),
    ("3_domain_pretraining", ("cpt-qlora", "cpt-sft")),
    ("4_preference_optimization", ("dpo", "orpo", "kto")),
    ("5_verified_reward_optimization", ("grpo", "dapo", "gspo")),
)

MODELS = {
    "0.5b": (ROOT / "projects" / "text2sql" / "study-0.5b.toml", ROOT / "runs" / "text2sql" / "all-methods-spider"),
    "3b": (ROOT / "projects" / "text2sql" / "study-3b.toml", STUDY / "3b"),
}


def method_runs(label, method):
    """Preserve the original small-model results; store corrected rollouts separately."""
    if label == "0.5b" and EXPERIMENTS[method].objective in POLICY_OBJECTIVES:
        return STUDY / "0.5b-policy-left-padding"
    return MODELS[label][1]


def ensure_policy_parent(label, runs):
    if label == "0.5b" and runs != MODELS[label][1]:
        source = MODELS[label][1] / f"seed-{SEED}" / "sft-qlora"
        destination = runs / f"seed-{SEED}" / "sft-qlora"
        if not destination.exists():
            destination.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=destination.parent, prefix=".parent-") as temporary:
                staging = Path(temporary) / "sft-qlora"
                staging.mkdir()
                shutil.copytree(source / "model", staging / "model")
                shutil.copy2(source / "train.json", staging / "train.json")
                staging.rename(destination)


def run_command(command, log, environment):
    """Write child output live to a file and return a reproducible status."""
    started = time.perf_counter()
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("w", encoding="utf-8") as stream:
        stream.write(subprocess.list2cmdline(command) + "\n\n")
        stream.flush()
        result = subprocess.run(command, cwd=ROOT, env=environment, stdout=stream, stderr=subprocess.STDOUT)
    tail = log.read_text(encoding="utf-8", errors="replace")[-4000:]
    status = "completed" if result.returncode == 0 else "failed"
    if result.returncode and any(term in tail.lower() for term in ("out of memory", "cuda oom", "cuda error: out of memory")):
        status = "out_of_memory"
    return {"status": status, "returncode": result.returncode, "wall_seconds": round(time.perf_counter()-started, 2), "log": str(log.relative_to(ROOT)), "error": tail if result.returncode else None}


def run_model(label, methods=None, *, bf16=False, vram_limit=7700, recompute=False, kto_precompute=False):
    config, runs = MODELS[label]
    journal_path = STUDY / f"{label}-status.json"
    journal = read_json(journal_path) if journal_path.exists() else {}
    environment = os.environ.copy()
    environment.update(PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8")
    # Keep generated kernels and compiler caches inside the project workspace.
    environment.update(
        TRITON_HOME=str(ROOT / ".cache"),
        TRITON_CACHE_DIR=str(ROOT / ".cache" / ".triton" / "cache"),
        TORCHINDUCTOR_CACHE_DIR=str(ROOT / ".cache" / "torchinductor"),
    )
    if label == "3b":
        environment["FINETUNE_VRAM_LIMIT_MIB"] = str(vram_limit)
    if recompute:
        # Recompute every checkpointed layer instead of retaining extra activations.
        environment["UNSLOTH_GC_KEEP_LAYERS"] = "0"
    def command_for(method):
        return [sys.executable, "-m", "finetune_lab", "--project", "text2sql", "--profile", "smoke", "--config", str(config), "--data", str(DATA), "--runs", str(method_runs(label, method)), "--seed", str(SEED)]

    def record(method, phase, status):
        journal.setdefault(method, {})[phase] = status
        write_json(journal_path, journal)
        print(f"{label:>4} | {method:12} | {phase:12} | {status['status']}", flush=True)

    for stage, names in STAGES:
        print(f"\n{label} — {stage}", flush=True)
        for name in names:
            if methods and name not in methods:
                continue
            runs = method_runs(label, name)
            ensure_policy_parent(label, runs)
            run_root = runs / f"seed-{SEED}"
            command = command_for(name)
            spec = EXPERIMENTS[name]
            if spec.objective != "baseline":
                # 3B BF16 parameters plus their gradients alone exceed 8 GiB.
                if label == "3b" and name == "sft-full":
                    record(name, "train", {"status": "infeasible_vram", "error": "Full 3B tuning requires approximately 12 GB for BF16 parameters and gradients alone, before optimizer state and activations."})
                    continue
                if spec.parent and not (run_root / spec.parent / "train.json").is_file():
                    record(name, "train", {"status": "blocked_parent", "error": f"Required {spec.parent} checkpoint is unavailable."})
                    continue
                record(name, "train", {"status": "running"})
                method_environment = environment.copy()
                previous_manifest = run_root / name / "train.json"
                precompute = name == "kto" and (kto_precompute or (previous_manifest.is_file() and read_json(previous_manifest)["configuration"].get("precompute_reference_log_probs", False)))
                if precompute:
                    method_environment["FINETUNE_KTO_PRECOMPUTE_REFERENCE"] = "1"
                suffix = "-recompute" if recompute else ""
                if precompute:
                    suffix += "-precomputed-reference"
                status = run_command([*command, "train", name], STUDY / "logs" / label / f"{name}-train{suffix}.log", method_environment)
                status["recompute_all_layers"] = recompute
                status["precompute_reference_log_probs"] = bool(precompute)
                record(name, "train", status)
                if status["status"] != "completed":
                    continue
            record(name, "native", {"status": "running"})
            status = run_command([*command, "evaluate", name, "--context", str(CONTEXT), "--inference", "native"], STUDY / "logs" / label / f"{name}-native.log", environment)
            record(name, "native", status)

    if bf16:
        for _, names in STAGES:
            for name in names:
                # Baseline and full-model BF16 inference are already measured natively.
                if EXPERIMENTS[name].objective == "baseline" or EXPERIMENTS[name].weights in {"full", "bf16"}:
                    continue
                if methods and name not in methods:
                    continue
                run_root = method_runs(label, name) / f"seed-{SEED}"
                command = command_for(name)
                if not (run_root / name / "train.json").is_file():
                    continue
                record(name, "bf16", {"status": "running"})
                status = run_command([*command, "evaluate", name, "--context", str(CONTEXT), "--inference", "bf16"], STUDY / "logs" / label / f"{name}-bf16.log", environment)
                record(name, "bf16", status)


def prepare_preflight():
    data = Data.open(DATA, "text2sql")
    train = data.split("train", 96, seed=SEED)
    test = data.split("test", 48, seed=SEED)
    preflight = {
        "dataset": "filtered Spider train/dev",
        "train_count": len(train),
        "eval_count": len(test),
        "train_fingerprint": data.fingerprint(train),
        "eval_fingerprint": data.fingerprint(test),
        "training_database_ids": len({r["db_id"] for r in train}),
        "test_database_ids": len({r["db_id"] for r in test}),
        "eval_context": CONTEXT,
    }
    write_json(MODELS["0.5b"][1] / "preflight.json", preflight)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("0.5b", "3b", "both"), default="both")
    parser.add_argument("--methods", nargs="+", choices=EXPERIMENTS)
    parser.add_argument("--bf16", action="store_true", help="Additionally evaluate trained adapters at a common BF16 precision")
    parser.add_argument("--vram-limit", type=int, default=7700, help="PyTorch allocator limit in MiB for the 3B model")
    parser.add_argument("--recompute", action="store_true", help="Retry a memory-limited training method with all checkpointed layers recomputed")
    parser.add_argument("--kto-precompute", action="store_true", help="Precompute KTO's fixed reference log probabilities to reduce simultaneous GPU allocations")
    parser.add_argument("--skip-report", action="store_true", help="Skip generating the final CSV and PDF")
    args = parser.parse_args()
    prepare_preflight()
    for label in MODELS if args.model == "both" else (args.model,):
        run_model(label, args.methods, bf16=args.bf16, vram_limit=args.vram_limit, recompute=args.recompute, kto_precompute=args.kto_precompute)
    if not args.skip_report:
        subprocess.run([sys.executable, str(ROOT / "report_study.py")], cwd=ROOT, check=True)


if __name__ == "__main__":
    main()

import argparse
import json
import subprocess
import sys
from pathlib import Path

from . import benchmark
from .config import CORE, EXPERIMENTS, PROFILES, PROJECTS, Settings, experiments_for, training_order
from .data import SOURCES, Data, prepare
from .models import doctor
from .training import train


def parser() -> argparse.ArgumentParser:
    cli = argparse.ArgumentParser(description="Unsloth training and held-out benchmark lab")
    cli.add_argument("--project", choices=PROJECTS, default="text2sql")
    cli.add_argument("--profile", choices=PROFILES, default="smoke")
    cli.add_argument("--config", type=Path, help="Override the project's TOML file")
    cli.add_argument("--data", type=Path, help="Prepared training data directory")
    cli.add_argument("--runs", type=Path, help="Root for model and evaluation artifacts")
    cli.add_argument("--seed", type=int, default=3407)
    commands = cli.add_subparsers(dest="command", required=True)
    commands.add_parser("doctor", help="Check installed GPU dependencies and CUDA")
    commands.add_parser("methods", help="List experiments for the selected project")
    setup = commands.add_parser("prepare", help="Prepare synthetic or public benchmark data")
    setup.add_argument("--source", default="synthetic", choices=sorted(set(sum(SOURCES.values(), ()))))
    setup.add_argument("--input", type=Path, help="Spider/JSONL directory or BIRD JSON/JSONL file")
    setup.add_argument("--databases", type=Path, help="BIRD directory containing per-database SQLite files")
    training = commands.add_parser("train", help="Train one method and any required parent stage")
    training.add_argument("name", choices=EXPERIMENTS)
    evaluation = commands.add_parser("evaluate", help="Benchmark a pretrained baseline or trained run")
    evaluation.add_argument("name", choices=EXPERIMENTS)
    evaluation_options(evaluation)
    matrix = commands.add_parser("matrix", help="Train and evaluate experiments in separate GPU processes")
    matrix.add_argument("names", nargs="*", metavar="METHOD")
    matrix.add_argument("--all", action="store_true", help="Run every experiment for this project")
    evaluation_options(matrix)
    report = commands.add_parser("compare", help="Build CSV and JSON tables from metric reports")
    report.add_argument("--root", type=Path)
    report.add_argument("--out", type=Path)
    report.add_argument("--benchmark-id", help="Filter by benchmark signature or unique prefix")
    score = commands.add_parser("score", help="Score an existing JSONL prediction file on the CPU")
    score.add_argument("predictions", type=Path)
    score.add_argument("--out", type=Path, required=True)
    score.add_argument("--label", default="external")
    demo = commands.add_parser("demo", help="Check the scorer with gold and intentionally incomplete fixtures")
    demo.add_argument("--out", type=Path)
    bird = commands.add_parser("export-bird", help="Write predictions in the BIRD Mini-Dev evaluator format")
    bird.add_argument("predictions", type=Path)
    bird.add_argument("--out", type=Path, required=True)
    return cli


def evaluation_options(command):
    command.add_argument("--eval-data", type=Path, help="Different held-out dataset, such as BIRD")
    command.add_argument("--context", type=int, help="Generation context window. Defaults to training max_length.")
    command.add_argument("--inference", choices=("native", "bf16"), default="native")


def emit(value):
    print(json.dumps(value, ensure_ascii=True, indent=2))


def check_names(task, names):
    allowed = experiments_for(task)
    if invalid := set(names) - set(allowed):
        raise ValueError(f"Unknown methods for {task}: {', '.join(sorted(invalid))}")


def run_matrix(args, cli_dir, root):
    names = list(experiments_for(args.project)) if args.all else args.names or list(CORE)
    if args.all and args.names:
        raise ValueError("Choose explicit methods or --all")
    check_names(args.project, names)
    command = [
        sys.executable, "-m", "finetune_lab", "--project", args.project, "--profile", args.profile,
        "--seed", str(args.seed), "--data", str(cli_dir), "--runs", str(args.runs),
    ]
    if args.config:
        command.extend(["--config", str(args.config)])
    options = ["--inference", args.inference]
    if args.eval_data:
        options.extend(["--eval-data", str(args.eval_data)])
    if args.context:
        options.extend(["--context", str(args.context)])
    failures = set()
    for name in training_order(names):
        spec = EXPERIMENTS[name]
        if spec.objective == "baseline":
            continue
        if spec.parent in failures or subprocess.run([*command, "train", name]).returncode:
            failures.add(name)
    for name in dict.fromkeys(names):
        if name not in failures and subprocess.run([*command, "evaluate", name, *options]).returncode:
            failures.add(name)
    if any(root.rglob("metrics.json")):
        benchmark.report(root, root / "comparison")
        print(f"Comparison written to {root / 'comparison.csv'}")
    if failures:
        print(f"Failed experiments: {', '.join(sorted(failures))}", file=sys.stderr)
    return int(bool(failures))


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    cmd = args.command
    data_dir = args.data or Path("data") / args.project / getattr(args, "source", "synthetic")
    args.runs = args.runs or Path("runs") / args.project / data_dir.name / args.profile
    run_root = args.runs / f"seed-{args.seed}"
    try:
        if cmd == "doctor":
            info = doctor()
            emit(info)
            return int("error" in info)
        if cmd == "methods":
            emit({name: vars(EXPERIMENTS[name]) for name in experiments_for(args.project)})
            return 0
        if cmd == "prepare":
            emit(prepare(args.project, args.source, data_dir, args.input, args.databases))
            return 0
        if cmd == "compare":
            report_root = args.root or args.runs
            emit({"rows": benchmark.report(report_root, args.out or report_root / "comparison", args.benchmark_id)})
            return 0
        if cmd == "export-bird":
            bird = Data.open(data_dir, "text2sql")
            emit({"predictions": benchmark.export_bird(bird, args.predictions, args.out),
                  "output": str(args.out)})
            return 0
        settings = Settings.load(args.project, args.profile, args.config)
        if cmd == "matrix":
            return run_matrix(args, data_dir, run_root)
        if cmd in {"train", "evaluate"}:
            check_names(args.project, [args.name])
        if cmd == "evaluate":
            data = Data.open(args.eval_data or data_dir, args.project)
            context = settings.max_length if args.context is None else args.context
            if context <= settings.max_new_tokens:
                raise ValueError("Context must exceed the completion token budget")
            location, metrics = benchmark.evaluate(
                settings, data, args.seed, args.name, run_root, context, args.inference
            )
            print(location / "metrics.json")
            emit({key: metrics[key] for key in (*benchmark.METRICS[args.project], "examples", "over_context")})
            return 0
        data = Data.open(data_dir, args.project)
        if cmd == "train":
            if EXPERIMENTS[args.name].objective == "baseline":
                raise ValueError("Baselines use evaluate directly")
            for name in training_order([args.name]):
                emit(train(settings, data, args.seed, name, run_root))
        elif cmd == "score":
            emit(benchmark.replay(settings, data, args.label, args.out, predictions_path=args.predictions))
        elif cmd == "demo":
            output = args.out or Path("runs") / args.project / "scorer-demo"
            for key in ("gold", "mixed"):
                emit(benchmark.replay(settings, data, key, output / key, mock=key == "mixed"))
            benchmark.report(output, output / "comparison")
        return 0
    except (OSError, ValueError, RuntimeError, ImportError, TypeError) as error:
        print(f"{type(error).__name__}: {error}", file=sys.stderr)
        return 1

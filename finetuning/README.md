# Unsloth local fine-tuning lab

**Start with [LEARNING_FLOW.md](LEARNING_FLOW.md).** It follows the code and data from the pretrained model through supervised tuning, preference optimization, verified-reward learning and the two-model comparison. The [study runner](study.py) executes these stages in order and evaluates each finished method. The [PDF comparison](results/text2sql/two-model-study/text-to-sql-model-comparison.pdf) and [side-by-side CSV](results/text2sql/two-model-study/two-model-comparison.csv) are generated from measured artifacts by [report_study.py](report_study.py).

This Python project fine-tunes and evaluates Qwen2.5-0.5B-Instruct and Qwen2.5-Coder-3B-Instruct for SQLite text-to-SQL. The 0.5B model remains the default. The controlled two-model study uses pinned model revisions and the same selected Spider data and evaluation settings. [0.5B model card](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) · [3B model card](https://huggingface.co/Qwen/Qwen2.5-Coder-3B-Instruct)

| Project | Training and evaluation data | Primary metric |
| --- | --- | --- |
| [Text-to-SQL](projects/text2sql/README.md) | Synthetic SQLite databases, Spider 1.0 train/dev, or your own JSONL. BIRD Mini-Dev SQLite is available as a separate evaluation set. | Query execution accuracy |

## Windows setup

From the project directory, use the installed Python 3.12 via `uv`. The default system Python on this machine is 3.15. The pins below target the RTX 5060 Laptop GPU with 8 GB VRAM and CUDA 12.8 wheels. The same CUDA wheel pairing is available on Linux. [PyTorch CUDA wheel versions](https://pytorch.org/get-started/previous-versions/#v2100) · [Unsloth Windows setup](https://unsloth.ai/docs/get-started/install/windows-installation)

```powershell
uv venv --python 3.12 .venv
$p = ".\.venv\Scripts\python.exe"
uv pip install --python $p --index-url https://download.pytorch.org/whl/cu128 "torch==2.10.0" "torchvision==0.25.0"
uv pip install --python $p -r requirements-gpu.txt
uv pip check --python $p
& $p -m finetune_lab doctor
```

The optional PDF generator uses `requirements-report.txt`. For a new installation, use `uv pip install --python $p -r requirements-report.txt` before generating a report.

The first model run downloads the checkpoint. Once dependencies and weights are cached, set `HF_HUB_OFFLINE=1` for offline runs. GRPO uses Transformers generation and does not require vLLM. Full-parameter SFT and the more memory-intensive preference or rollout runs may require a shorter context on an 8 GB GPU. [Unsloth fine-tuning guide](https://unsloth.ai/docs/get-started/fine-tuning-llms-guide) · [Unsloth reinforcement learning guide](https://unsloth.ai/docs/get-started/reinforcement-learning-rl-guide)

## First experiments

```powershell
& $p -m finetune_lab --project text2sql prepare
& $p -m finetune_lab --project text2sql matrix base-4bit sft-qlora
```

Use the `prepare` command to generate synthetic datasets on a fresh checkout. The default `smoke` profile takes two optimizer steps and scores 12 examples for an end-to-end check. For the full held-out split, set `--profile benchmark` before the subcommand. That profile uses one training epoch and caps the proposed training subset at 1,500 examples. The project guides show the public datasets and commands.

## Methods

| Run | What it trains or measures |
| --- | --- |
| `base`, `base-4bit`, `base-8bit` | Untrained baselines at BF16, 4-bit and 8-bit |
| `sft-lora`, `sft-lora8`, `sft-qlora` | Same supervised objective and adapter rank with BF16, 8-bit, or 4-bit frozen base weights |
| `sft-full` | Updates all parameters with the same supervised objective |
| `cpt-qlora`, `cpt-sft` | Continued causal language modeling on train-only domain text. The second run follows that stage with task SFT. |
| `dpo`, `orpo` | Preference pairs with verified or deliberately corrupted alternatives |
| `kto` | Binary desirable/undesirable labels from the same examples |
| `grpo`, `dapo`, `gspo` | Reward-based training after SFT. The DAPO run uses the token-level DAPO loss and asymmetric clipping. The GSPO run uses sequence-level ratios and asymmetric clipping. |

The CPT corpus reuses the training split as plain domain text, so it serves as a small continued-training exercise. DAPO and GSPO demonstrate the listed objective settings on a single GPU. The lessons cover supervised tuning, adapter precision, full tuning, continued pretraining, preference optimization, and reward-based post-training. [Unsloth method guide](https://unsloth.ai/docs/get-started/fine-tuning-llms-guide) · [TRL GRPO configuration](https://huggingface.co/docs/trl/v0.29.0/en/grpo_trainer)

## Read the results

```powershell
& $p -m finetune_lab --project text2sql compare
```

Each seeded run records the experiment settings, dataset fingerprint, package versions, checkpoint size, GPU peak allocation, training time, and trainer logs. Each evaluation adds predictions, per-example outcomes, generation latency, throughput, and a metrics JSON. The comparison command writes CSV and JSON. Compare rows with the same `benchmark_id`. For a precision-controlled evaluation, use `--inference bf16` on all relevant runs. Native mode instead measures the way each run is typically deployed. When comparing multistage methods, use `pipeline_seconds` and `pipeline_peak_mib` to include the parent stage.

Use different `--seed` values with the same dataset and profile to check training stability. The seeded train subset can vary with the training seed. The evaluation subset stays fixed. The opt-in `matrix --all` runs every recipe. You can name a smaller set of methods, and the CLI runs required parent stages automatically.

## Offline scorer verification

```powershell
& $p -m unittest discover -s tests
& $p -m finetune_lab --project text2sql --profile benchmark demo --out runs\recheck-sql
```

The fixture predictions deliberately produce 100% for the gold inputs and 66.67% when every third completion is blank. These results verify scoring and reporting. Real accuracy, speed, and VRAM metrics come from `matrix` or `evaluate` with loaded weights.

## Source layout

- `projects/text2sql/` holds the task configuration and user-facing workflow.
- `finetune_lab/tasks/text2sql.py` holds SQL prompts, targets, and execution verification.
- `finetune_lab/data.py` prepares datasets and checks split isolation.
- `finetune_lab/models.py` loads Unsloth lazily so the CPU tools work without GPU packages.
- `finetune_lab/training.py` builds trainer inputs, configures each objective, and saves checkpoints.
- `finetune_lab/benchmark.py` runs evaluation, replays predictions, builds reports, and exports BIRD submissions.

The [code walkthrough](CODE_WALKTHROUGH.md) explains the full SQL pipeline. The [all-methods comparison CSV](results/text2sql/all-methods-spider/all-methods-comparison.csv) preserves the measured Qwen2.5-0.5B-Instruct results on the matched Spider sample.

## Recreate the matched Spider study

Download the official Spider 1.0 archive from the [dataset site](https://yale-lily.github.io/spider), store it at `data/downloads/spider/spider_data.zip`, and extract its `spider_data` directory into that same folder. The published ID manifests recreate the filtered 6,906 training and 1,034 dev records in their original order without redistributing the dataset.

```powershell
& $p prepare_study_data.py --spider data/downloads/spider/spider_data
& $p study.py --model 3b --methods base-4bit sft-qlora --bf16
# Optional full method study
& $p study.py --model both --bf16
```

The saved adapter is under `runs/text2sql/two-model-study/3b/seed-3407/sft-qlora/model/`. Use this local output for serving. Historical metrics in `results/` are separate from fresh `runs/`; SQL text in the published per-example evidence is represented by SHA-256 hashes. The historical dataset fingerprint includes absolute database paths, so a new checkout can have a different fingerprint despite the same selected IDs and database contents.

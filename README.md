# Text-to-SQL LLM Lab

End-to-end local LLM engineering study, from fine-tuning small Qwen models on Spider to benchmarking a single merged checkpoint with vLLM and SGLang. The experiments were run on an NVIDIA RTX 5060 Laptop GPU with 8 GB VRAM.

## Measured highlights

- **3B QLoRA:** 56.25% to **75.00%** execution accuracy at native 4-bit inference (+18.75 percentage points); 70.97 s training and 3,995.4 MiB peak allocated training memory.
- **0.5B common-BF16 comparison:** pretrained BF16 27.08%; best measured 8-bit LoRA adapter evaluated in BF16 39.58% (+12.50 percentage points).
- The study covers 15 baseline/training recipes, including LoRA, QLoRA, full SFT, continued pretraining, DPO, ORPO, KTO, GRPO, DAPO and GSPO. Two 3B training recipes were infeasible or ran out of memory.
- Both serving engines achieved **68.75%** (33/48) execution accuracy and 97.92% exact output agreement. vLLM reached 42.93 output tokens/s versus SGLang's 31.70 at concurrency 2.
- Prometheus, Grafana and NVML telemetry returned data for all 22 dashboard panels on each engine.

All figures are from the saved runs. This is a controlled Spider pilot, with 96 selected training questions, 48 held-out questions, 24 optimizer steps per training variant, one seed and one laptop GPU. It is not a full Spider leaderboard score or a BIRD submission.

## Architecture

```mermaid
flowchart LR
    A[Spider SQLite + question and schema] --> B[Unsloth / PEFT / TRL]
    B --> C[Pretrained baseline and SFT]
    C --> D[Preference and verified-reward training]
    C --> E[SQLite execution benchmark]
    D --> E
    E --> F[Select the 3B QLoRA checkpoint]
    F --> G[Merge with PEFT in BF16]
    G --> H[vLLM]
    G --> I[SGLang]
    H --> J[Shared streaming benchmark client]
    I --> J
    J --> K[Measured CSV and charts]
    H --> M[Prometheus]
    I --> M
    J --> M
    N[NVML GPU exporter] --> M
    M --> O[Grafana]
```

## Fine-tuning results

Native precision follows each recipe's own weight format. Common BF16 evaluation controls inference precision where measured. Training memory is PyTorch peak allocated VRAM, while the serving table uses peak sampled GPU memory from NVML. A dash means no measurement applies or the run did not complete.

| Method | 0.5B native accuracy % | 3B native accuracy % | 0.5B BF16 accuracy % | 3B BF16 accuracy % | 0.5B training MiB | 3B training MiB | 0.5B training s | 3B training s | 3B status |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| base-4bit | 22.92 | 56.25 | ? | ? | ? | ? | ? | ? | baseline |
| base-8bit | 29.17 | 62.50 | ? | ? | ? | ? | ? | ? | baseline |
| base | 27.08 | 62.50 | 27.08 | 62.50 | ? | ? | ? | ? | baseline |
| sft-qlora | 33.33 | 75.00 | 33.33 | 70.83 | 1,902.6 | 3,995.4 | 27.1 | 71.0 | completed |
| sft-lora8 | 33.33 | 75.00 | 39.58 | 75.00 | 5,110.2 | 6,109.6 | 117.4 | 98.1 | completed |
| sft-lora | 37.50 | 72.92 | 37.50 | 72.92 | 2,537.0 | 6,293.5 | 23.3 | 80.2 | completed |
| sft-full | 12.50 | ? | 12.50 | ? | 3,268.9 | ? | 45.5 | ? | infeasible_vram |
| cpt-qlora | 20.83 | 60.42 | 31.25 | 64.58 | 1,978.0 | 4,639.2 | 24.0 | 68.5 | completed |
| cpt-sft | 31.25 | 75.00 | 33.33 | 70.83 | 1,902.6 | 4,648.4 | 25.8 | 74.1 | completed |
| dpo | 33.33 | 75.00 | 33.33 | 72.92 | 3,397.2 | 4,826.5 | 52.1 | 127.9 | completed |
| orpo | 33.33 | 75.00 | 33.33 | 70.83 | 3,383.6 | 4,356.7 | 34.6 | 106.4 | completed |
| kto | 31.25 | ? | 33.33 | ? | 8,363.2 | ? | 180.1 | ? | out_of_memory |
| grpo | 31.25 | 75.00 | 35.42 | 72.92 | 821.7 | 2,906.5 | 124.5 | 146.3 | completed |
| dapo | 33.33 | 75.00 | 33.33 | 72.92 | 821.7 | 2,906.5 | 102.1 | 145.8 | completed |
| gspo | 31.25 | 75.00 | 33.33 | 72.92 | 733.5 | 2,701.0 | 67.8 | 111.0 | completed |

### Native inference comparison

| Method | 0.5B mean ms | 3B mean ms | 0.5B p95 ms | 3B p95 ms | 0.5B tok/s | 3B tok/s | 0.5B peak MiB | 3B peak MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| base-4bit | 761.3 | 2,229.5 | 1,464.0 | 3,938.7 | 46.03 | 15.50 | 502.4 | 2,155.5 |
| base-8bit | 5,125.2 | 1,999.5 | 7,995.0 | 3,732.9 | 8.09 | 16.66 | 692.0 | 6,048.5 |
| base | 1,049.2 | 1,996.4 | 1,775.6 | 3,824.1 | 41.89 | 16.69 | 1,009.1 | 6,048.5 |
| sft-qlora | 1,108.0 | 2,482.3 | 2,267.1 | 6,186.1 | 28.75 | 13.08 | 537.6 | 2,265.4 |
| sft-lora8 | 5,901.1 | 3,047.5 | 12,107.0 | 7,038.1 | 5.81 | 10.36 | 714.8 | 6,140.1 |
| sft-lora | 1,183.0 | 2,874.5 | 2,719.6 | 6,683.5 | 28.69 | 10.97 | 1,036.1 | 6,137.9 |
| sft-full | 756.2 | ? | 1,700.7 | ? | 43.81 | ? | 1,009.1 | ? |
| cpt-qlora | 1,161.7 | 3,252.7 | 2,166.4 | 6,788.5 | 29.41 | 10.43 | 537.6 | 2,265.4 |
| cpt-sft | 1,028.3 | 3,377.2 | 2,206.9 | 7,141.6 | 30.09 | 9.59 | 537.6 | 2,265.4 |
| dpo | 1,106.2 | 3,208.7 | 2,212.0 | 7,858.8 | 29.83 | 10.11 | 537.6 | 2,265.4 |
| orpo | 1,065.5 | 3,124.3 | 2,237.1 | 7,090.6 | 29.08 | 10.39 | 537.6 | 2,265.4 |
| kto | 1,122.8 | ? | 2,441.5 | ? | 29.71 | ? | 537.6 | ? |
| grpo | 2,590.0 | 2,838.8 | 5,858.4 | 6,366.6 | 12.87 | 11.43 | 537.6 | 2,265.4 |
| dapo | 2,283.2 | 10,659.0 | 5,030.6 | 6,621.5 | 14.10 | 3.05 | 537.6 | 2,265.4 |
| gspo | 1,934.7 | 2,980.8 | 3,509.0 | 6,645.2 | 17.20 | 10.89 | 537.6 | 2,265.4 |

Training time and memory above are per method stage. The detailed comparison includes parent-stage/pipeline costs, reserved versus allocated memory, optimizer steps, trainable parameters, exact match, execution success, reference errors, reward/preference statistics, and the training failure records.

- [Full two-model comparison CSV](finetuning/results/text2sql/two-model-study/two-model-comparison.csv)
- [Detailed CSV](finetuning/results/text2sql/two-model-study/comparison-detailed.csv) ? [PDF report](finetuning/results/text2sql/two-model-study/text-to-sql-model-comparison.pdf)
- [0.5B all-methods report](finetuning/results/text2sql/all-methods-spider/all-methods-comparison.csv)
- [Verification of 48 measured evaluations](finetuning/results/text2sql/two-model-study/verification.json)
- [Study selection and dataset evidence](finetuning/study-data/) ? [Fine-tuning source and setup](finetuning/README.md)

The synthetic scorer-demo fixtures are retained separately as scorer checks and are not used in these model comparisons.

## Serving results

The exact 3B QLoRA adapter was merged into its pinned Qwen2.5-Coder-3B-Instruct base in BF16. The quality pass and two small load tests use the same prompt format, greedy decoding, token IDs, context (1,280 tokens), and 15,824-token KV capacity. The required nominal memory fractions differ (vLLM 0.84; SGLang 0.94) because the installed engines reject the other setting on this device. The full report documents those observed startup failures. Each load test contains 2 warmup and 5 measured requests, one repetition.

| Engine | Concurrency | Output tok/s | Req/s | TTFT p95 ms | TPOT p95 ms | E2E p95 ms | Peak VRAM MiB | Error rate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| sglang | 1 | 20.32 | 0.47 | 438.63 | 57.14 | 2544.40 | 7,703 | 0% |
| vllm | 1 | 26.90 | 0.62 | 181.03 | 38.62 | 2292.26 | 7,263 | 0% |
| sglang | 2 | 31.70 | 1.62 | 163.99 | 70.94 | 1407.93 | 7,703 | 0% |
| vllm | 2 | 42.93 | 2.19 | 203.87 | 34.47 | 908.06 | 7,263 | 0% |

Both engines scored 33/48 and returned identical text for 47/48 questions. Both completed all short requests. The arithmetic throughput difference at concurrency 2 was 35.46% in this single short run; a larger repeated benchmark is needed to establish general speed rankings. The merged BF16 serving quality differs from the original native 4-bit training evaluation and is reported separately.

![Measured serving throughput](serving/results/charts/smoke-throughput.png)

![Provisioned Grafana dashboard](serving/results/observability/dashboard.png)

- [Serving report](serving/results/REPORT.md) ? [Load comparison CSV](serving/results/comparison.csv) ? [Quality comparison CSV](serving/results/quality-comparison.csv)
- [Raw measurement evidence](serving/results/raw/) ? [Charts](serving/results/charts/) ? [Serving code, commands and observability](serving/README.md)

## Reproduce on your machine

1. Clone this repository. Install Python 3.12 through `uv`, NVIDIA drivers, and Docker Desktop with WSL2/Linux GPU support (or Docker with NVIDIA Container Toolkit). Install GNU Make.
2. Set up the fine-tuning environment using the [pinned CUDA/Python instructions](finetuning/README.md).
3. Obtain the official [Spider 1.0 dataset](https://yale-lily.github.io/spider) in `finetuning/data/downloads/spider/`. Keep the official archive as `spider_data.zip` and extract the `spider_data` folder. Prepare the exact study IDs and train the selected adapter:

```powershell
cd finetuning
$p = ".\.venv\Scripts\python.exe"
& $p prepare_study_data.py --spider data/downloads/spider/spider_data
& $p study.py --model 3b --methods base-4bit sft-qlora --bf16
# Optional full two-model training comparison
& $p study.py --model both --bf16
```

4. Configure the serving environment with your own credentials:

```powershell
cd ../serving
Copy-Item .env.example .env
# Edit .env to use your own Grafana password
make all
```

Example `serving/.env` contents (choose a unique password):

```dotenv
GRAFANA_ADMIN_USER=admin
GRAFANA_ADMIN_PASSWORD='replace-with-your-own-password'
```

The public repository contains only the placeholder `.env.example`. The real `.env` is ignored. No API credentials are needed for public Qwen weights. Use your own Hugging Face authentication locally if your environment requires it. The app's Grafana and Prometheus ports are bound to localhost. Only one engine serves on the GPU at a time. `make all` reproduces the reduced serving comparison; `make bench` implements the optional larger ABBA experiment matrix.

## What is included

- `finetuning/`: training recipes, dataset preparation, SQLite scoring, tests, learning guides, actual metrics and original comparison reports.
- `serving/`: model merge, pinned Docker images, engine orchestration, common SSE client, SQLite quality evaluator, load generation, Grafana provisioning and charts.
- `finetuning/study-data/`: exact retained Spider IDs and metadata to recreate the study without redistributing the dataset.
- Published per-example output text is represented by SHA-256 hashes; numeric metrics, request timestamps, IDs and status are retained. Full local predictions remain available for rescoring in the original workspace.

Local model/checkpoint weights, SQLite databases, dataset downloads, virtual environments, compiler caches, full server logs, Docker storage, private environment files and credentials stay outside version control. The historical result snapshots are separated from generated fine-tuning runs. Some historical paths are relative to the original run layout, with machine-specific home paths removed. New executions create their own artifacts and fingerprints.

## Limitations

Small pilot dataset, one training seed, a single mobile GPU, and two short throughput tests. Full 3B SFT and 3B KTO exceeded the available memory. The optional larger serving sweep and BIRD official evaluation were not run. Compare metrics within the stated evaluation setup; no weights are published.

## Skills demonstrated

Python, PyTorch, Unsloth, Hugging Face Transformers, PEFT, TRL, QLoRA, LoRA, preference optimization, reinforcement learning, SQL, SQLite, execution-based evaluation, CUDA, Docker, vLLM, SGLang, asynchronous OpenAI-compatible APIs, Prometheus, Grafana, NVML, reproducible benchmarking and Git.

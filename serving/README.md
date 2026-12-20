# LLM Serving Lab

Serve the selected Spider Text-to-SQL QLoRA adapter merged into `Qwen/Qwen2.5-Coder-3B-Instruct` on one RTX 5060 laptop GPU. The adapter metadata pins the base revision. All performance numbers must originate in actual requests in `results/raw/`.

## Reproduce locally

Requirements are Docker Desktop with the WSL2 Linux GPU backend, NVIDIA drivers supporting the pinned CUDA images, Python 3.12, `uv`, GNU Make, and the existing fine-tuning project's CUDA-enabled Python environment and cached base weights. The paths in `inputs.json` resolve relative to this directory, with the sibling `finetuning/` directory supplying the locally trained adapter. Train the adapter and prepare Spider using the [fine-tuning instructions](../finetuning/README.md). The exact 48 held-out IDs are included in `data/eval_ids.json`. All training and model serving are local. The included results are a historical snapshot; creating weights and downloading Spider are local setup steps.

```powershell
Copy-Item .env.example .env
# Edit .env and choose your own Grafana password
make all
```

With GNU Make already on PATH, use `make all`. The original experiment used GNU Make 4.4.1. `uv.lock` pins the client tooling and `images.lock.json` pins the exact engine and observability Docker digests. A clean checkout must have access to the inputs and base weights. Change the paths in `inputs.json` if the original project lives elsewhere. On Windows, ensure your Windows account has read access to merged model files so the Docker Desktop bind mount succeeds, particularly if the model was created under a different sandbox account.

Run one phase at a time while learning the pipeline.

| Command | Purpose |
|---|---|
| `make env` | Install locked client dependencies and audit Docker GPU access |
| `make prep` | Merge QLoRA with its exact base, hash weights, tokenize Spider, and generate five Transformers sanity outputs |
| `make discover` | Inspect pinned image versions, CUDA SM support, and actual CLI help |
| `make obs-up` | Provision Prometheus, Grafana and the NVML exporter |
| `make serve ENGINE=vllm` | Stop earlier serving containers, verify VRAM release, start vLLM, and smoke-test five prompts |
| `make serve ENGINE=sglang` | Switch to SGLang and run the same smoke prompts |
| `make eval` | Evaluate the same 48 Spider examples on both engines |
| `make smoke` | Small explicitly labeled load-generator smoke, separate from the full study |
| `make bench` | Optional full ABBA experiment matrix |
| `make report` | Generate T1–T8, measured charts, findings and comparison CSV |
| `make stop` | Stop only the lab serving containers and wait for NVML VRAM release |

## Architecture

```mermaid
flowchart LR
    A[Spider and exact prompt template] --> P[Prepared token IDs]
    L[3B base and QLoRA adapter] --> M[Merged BF16 safetensors]
    M --> V[vLLM container]
    M --> S[SGLang container]
    P --> C[Same asyncio SSE client]
    C --> V
    C --> S
    V --> R[Raw JSONL]
    S --> R
    R --> E[Read-only SQLite execution score]
    R --> N[Report and charts]
    V --> T[Prometheus]
    S --> T
    G[NVML GPU exporter] --> T
    C --> T
    T --> D[Grafana dashboard]
```

The lifecycle manager permits one serving engine at a time. It captures server logs, cold start and KV capacity, and verifies released VRAM before switching using NVML inside WSL2 via Prometheus. Engine-specific flag spelling and cache allocator semantics are retained in the report. Initial vLLM auto allocation failed; the matching fixed-cache workaround uses the observed SGLang capacity rounded down to a common block size. The shared request payload uses the exact same prompt token IDs, greedy decoding and stop settings. The scoring code opens each SQLite database read-only with bounded execution and compares row multisets unless the gold SQL has a top-level ORDER BY.

## Observability

Open [Grafana](http://localhost:3000/d/llm-serving-lab) locally (credentials from your local `.env`) or [Prometheus](http://localhost:9090). The dashboard is provisioned automatically. Its JSON export is `results/observability/dashboard-export.json`; Prometheus query responses for every panel are recorded in `results/observability/*-panel-validation.json`. Engine metrics are discovered from actual `/metrics` responses and the native mappings are retained in `results/metric-map.json`. The load generator posts run annotations. Its own metrics endpoint is port 9109 while it runs.

![Actual Grafana dashboard with recorded quality-run annotations](results/observability/dashboard.png)

`make screenshot` uses a local headless Chrome installation and Node.js to capture the actual dashboard. The live dashboard API export is `results/observability/grafana-live-export.json`.

## Experiment design

The final requested scope is the 48-example quality evaluation and two short concurrency tests (1 and 2), with 2 warmups and 5 measured requests per test. `make all` runs this profile. The optional full `make bench` implements E1 concurrency 1, 2, 4, 8, 16, 32, 64 with cache on and mixed schemas; E2 cache on/off and mixed/schema-grouped ordering; E3 max sequence limits 16, 64, 128 at concurrency 64. Each full level uses 20 warmup requests, max(200, 20 × concurrency) measured requests, 3 repetitions and 30 seconds cooldown. The ABBA passes allocate repetitions A1, B1, B2–3, A2–3. E4 quantization is optional and has no measurements unless actually run. Only fully collected, matching configurations are eligible for resumption.

The real startup logs establish incompatible nominal memory fractions for this 3B BF16 checkpoint: vLLM requires a fraction below the observed free/total ratio (6.75/7.93 GiB), while SGLang requires more than 0.8606 to allocate KV cache. The reduced diagnostic comparison uses vLLM 0.84 and SGLang 0.94, both with the same measured 15,824-token KV pool. The report lists the difference explicitly; the short performance samples are exploratory.

## Read the code

- `llm_lab/audit.py`, `prep.py` — environment evidence, exact adapter merge and prompt preparation.
- `llm_lab/engines.py`, `gpu.py`, `serve/` — engine flags, Docker orchestration, GPU measurements, lifecycle checks.
- `llm_lab/client.py` — shared OpenAI streaming request and request-level timing.
- `eval/exec_accuracy.py`, `llm_lab/evaluate.py` — SQLite scoring and matched-quality evaluation.
- `observability/`, `llm_lab/observability.py`, `telemetry.py` — provisioned monitoring, native metric discovery, unified rules, annotations.
- `bench/loadgen.py`, `llm_lab/experiments.py` — repeatable closed-loop load and experiment matrix.
- `llm_lab/report.py` — aggregate saved measurements, comparison tables and charts.

## Results and limitations

See [REPORT.md](results/REPORT.md) for the actual measurements, incomplete experiments, troubleshooting and caveats. `results/comparison.csv` is produced if completed measured runs exist. The merged model is 3B rather than the generic 0.5B example in the task template. BF16 takes substantial VRAM on this mobile GPU; the two engines' memory fraction controls have different semantics. WSL2 host memory and kernel support, laptop power/temperature, prompt set and one model limit generalization. Publish only measured full repetitions with the configuration, image digests and quality sample size.

## Local configuration

Copy `.env.example` to `.env` and provide your own Grafana credentials. The example file contains placeholders. The real environment file and generated `observability/.env` remain local. For special characters in the password, use single quotes in the dotenv file. Model weights and downloaded data are also intentionally absent. Run `make screenshot` only if you want a new local screenshot.

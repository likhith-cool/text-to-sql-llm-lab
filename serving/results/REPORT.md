# LLM Serving Lab — measured comparison

Model: `Qwen/Qwen2.5-Coder-3B-Instruct` with the selected Spider QLoRA adapter, merged bfloat16.

The user reduced the experiment to the quality comparison and two short load tests. Completed diagnostic runs: **4**. The optional full matrix has 0/180 measured repetitions. Raw evidence is in `results/raw/`, launches in `results/launches/`, and server logs in `results/logs/`.

## T1. Environment and pinned versions

| Component | Observed |
| --- | --- |
| Host | Windows-11-10.0.26300-SP0 |
| Linux kernel | 6.18.58.1-microsoft-standard-WSL2 |
| Docker | 29.9.3 |
| GPU / driver / SM / VRAM | NVIDIA GeForce RTX 5060 Laptop GPU, 621.47, 12.0, 8151 MiB, 0 MiB |
| Python | 3.12.16 (main, Nov 24 2026, 16:59:49) [MSC v.1944 64 bit (AMD64)] |
| vllm | 0.35.0 / vllm/vllm-openai@sha256:626d4b152473e627bf5e90e91e4e37a654e9e3701c27926e89acec55a6cc3c56 / Torch 2.14.0+cu132 / CUDA 13.2 |
| sglang | 1.0.1 / lmsysorg/sglang@sha256:a5e89fd879e37fe08dedf8f764c3a9af54a018350b5e316b73f4dea3942f1850 / Torch 2.15.0+cu134 / CUDA 13.4 |
| prometheus | prometheus, version 3.17.0 (branch: HEAD, revision: 09044a3c117f4690a75518ae0ef591a9c7181939)   build user:       root@3af7b7cf674a   build date:       20261211-08:25:24   go version:       go1.27.4   platform:         linux/amd64   tags:             netgo,builtinassets  / prom/prometheus@sha256:a6f2ddb4d32d78318cb4b13444db5bc15121785be19b74599ae1067a9a20761c / Torch — / CUDA — |
| grafana | grafana version 13.4.0  / grafana/grafana@sha256:0dcf4655bb133fe9f477dadc16c89b28d3da234b4598221ea693c391ac0d68b2 / Torch — / CUDA — |
| exporter-base | Unavailable / python@sha256:d348349087e79cfc52b4a3eda389c62ff9cee8f71f01cafb9e0f4e3e7eb70c14 / Torch — / CUDA — |

## T2. Configuration parity

| Setting | vLLM | SGLang | Reason |
| --- | --- | --- | --- |
| Weights | Qwen/Qwen2.5-Coder-3B-Instruct | Qwen/Qwen2.5-Coder-3B-Instruct | Identical merged files; hashes in model.json |
| Dtype | bfloat16 | bfloat16 | Same BF16/FP16 |
| Context | 1280 | 1280 | Observed prompt distribution and output budget |
| Sampling | Greedy, same seed and stop IDs | Greedy, same seed and stop IDs | Same SSE request payload |
| Memory fraction | 0.84 | 0.94 | vLLM total engine budget vs SGLang static allocations; semantics differ |
| Max sequences | 64 / 16 / 128 | 64 / 16 / 128 | Experiment settings |
| Prefix cache | Explicit enable/disable | Radix cache on or --disable-radix-cache | SGLang help advertises negative switch |
| CUDA graphs | Eager | Prefill/decode disabled | Reduce graph reservation on 8 GB |
| Chunked prefill | 1024 | 1024 | Token budget |
| Scheduling | FCFS | FCFS | Same policy |

Actual launch flags (each invocation is retained):

| Engine | Launch | Status | Flags |
| --- | --- | --- | --- |
| sglang | sglang-20261220T194335641085 | failed | -m sglang.launch_server --model-path /model --host 0.0.0.0 --port 8000 --served-model-name sql-3b --dtype bfloat16 --context-length 1280 --mem-fraction-static 0.94 --max-running-requests 64 --random-seed 3407 --enable-metrics --chunked-prefill-size 1024 --disable-prefill-cuda-graph --disable-decode-cuda-graph --max-prefill-tokens 1024 --schedule-policy fcfs |
| sglang | sglang-20261220T194701629168 | completed | -m sglang.launch_server --model-path /model --host 0.0.0.0 --port 8000 --served-model-name sql-3b --dtype bfloat16 --context-length 1280 --mem-fraction-static 0.94 --max-running-requests 64 --random-seed 3407 --enable-metrics --chunked-prefill-size 1024 --disable-prefill-cuda-graph --disable-decode-cuda-graph --max-prefill-tokens 1024 --schedule-policy fcfs |
| sglang | sglang-20261220T204009630885 | completed | -m sglang.launch_server --model-path /model --host 0.0.0.0 --port 8000 --served-model-name sql-3b --dtype bfloat16 --context-length 1280 --mem-fraction-static 0.94 --max-running-requests 64 --page-size 16 --max-total-tokens 15824 --random-seed 3407 --enable-metrics --chunked-prefill-size 1024 --disable-prefill-cuda-graph --disable-decode-cuda-graph --max-prefill-tokens 1024 --schedule-policy fcfs |
| sglang | sglang-20261220T204927318917 | failed | -m sglang.launch_server --model-path /model --host 0.0.0.0 --port 8000 --served-model-name sql-3b --dtype bfloat16 --context-length 1280 --kv-cache-dtype bfloat16 --stream-interval 1 --sampling-defaults openai --mem-fraction-static 0.84 --max-running-requests 64 --page-size 16 --max-total-tokens 15824 --random-seed 3407 --enable-metrics --chunked-prefill-size 1024 --disable-prefill-cuda-graph --disable-decode-cuda-graph --max-prefill-tokens 1024 --schedule-policy fcfs |
| sglang | sglang-20261220T215244323871 | completed | -m sglang.launch_server --model-path /model --host 0.0.0.0 --port 8000 --served-model-name sql-3b --dtype bfloat16 --context-length 1280 --kv-cache-dtype bfloat16 --stream-interval 1 --sampling-defaults openai --mem-fraction-static 0.94 --max-running-requests 64 --page-size 16 --max-total-tokens 15824 --random-seed 3407 --enable-metrics --chunked-prefill-size 1024 --disable-prefill-cuda-graph --disable-decode-cuda-graph --max-prefill-tokens 1024 --schedule-policy fcfs |
| vllm | vllm-20261220T194328053757 | failed | serve /model --host 0.0.0.0 --port 8000 --served-model-name sql-3b --dtype bfloat16 --max-model-len 1280 --gpu-memory-utilization 0.94 --max-num-seqs 64 --seed 3407 --enable-prefix-caching --enable-chunked-prefill --max-num-batched-tokens 1024 --enforce-eager --scheduling-policy fcfs --generation-config vllm |
| vllm | vllm-20261220T194417437513 | failed | serve /model --host 0.0.0.0 --port 8000 --served-model-name sql-3b --dtype bfloat16 --max-model-len 1280 --gpu-memory-utilization 0.94 --max-num-seqs 64 --seed 3407 --enable-prefix-caching --enable-chunked-prefill --max-num-batched-tokens 1024 --enforce-eager --scheduling-policy fcfs --generation-config vllm |
| vllm | vllm-20261220T202441835542 | failed | serve /model --host 0.0.0.0 --port 8000 --served-model-name sql-3b --dtype bfloat16 --max-model-len 1280 --gpu-memory-utilization 0.94 --max-num-seqs 64 --seed 3407 --disable-extensible-kv-cache --enable-prefix-caching --enable-chunked-prefill --max-num-batched-tokens 1024 --enforce-eager --scheduling-policy fcfs --generation-config vllm |
| vllm | vllm-20261220T203856894993 | failed | serve /model --host 0.0.0.0 --port 8000 --served-model-name sql-3b --dtype bfloat16 --max-model-len 1280 --gpu-memory-utilization 0.94 --max-num-seqs 64 --seed 3407 --disable-extensible-kv-cache --block-size 16 --kv-cache-memory-bytes 583335936 --enable-prefix-caching --enable-chunked-prefill --max-num-batched-tokens 1024 --enforce-eager --scheduling-policy fcfs --generation-config vllm |
| vllm | vllm-20261220T204515101681 | completed | serve /model --host 0.0.0.0 --port 8000 --served-model-name sql-3b --dtype bfloat16 --max-model-len 1280 --gpu-memory-utilization 0.84 --kv-cache-dtype bfloat16 --stream-interval 1 --max-num-seqs 64 --seed 3407 --disable-extensible-kv-cache --block-size 16 --kv-cache-memory-bytes 583335936 --enable-prefix-caching --enable-chunked-prefill --max-num-batched-tokens 1024 --enforce-eager --scheduling-policy fcfs --generation-config vllm |
| vllm | vllm-20261220T213524219018 | completed | serve /model --host 0.0.0.0 --port 8000 --served-model-name sql-3b --dtype bfloat16 --max-model-len 1280 --gpu-memory-utilization 0.84 --kv-cache-dtype bfloat16 --stream-interval 1 --max-num-seqs 64 --seed 3407 --disable-extensible-kv-cache --block-size 16 --kv-cache-memory-bytes 583335936 --enable-prefix-caching --enable-chunked-prefill --max-num-batched-tokens 1024 --enforce-eager --scheduling-policy fcfs --generation-config vllm |

vLLM's initial extensible KV-cache warmup failed with zero available blocks. Disabling the allocator exposed the 6.75/7.93 GiB free-memory check. SGLang then rejected 0.84 and reported a minimum fraction of 0.8606. The diagnostic comparison uses the demonstrated viable fractions, 0.84 for vLLM and 0.94 for SGLang, with a matched 15,824-token fixed KV budget derived from the measured SGLang auto allocation. vLLM's `--kv-cache-memory-bytes` overrides cache sizing and SGLang's `--max-total-tokens` caps its pool. The nominal fraction requirement could not be met, so the timing results are exploratory and the difference is explicit.

## T3. Quality

| Engine | Examples | Correct | Execution accuracy | Invalid SQL | Timeout | Request errors |
| --- | --- | --- | --- | --- | --- | --- |
| vllm | 48 | 33 | 68.75% | 10.42% | 0.00% | 0.00% |
| sglang | 48 | 33 | 68.75% | 10.42% | 0.00% | 0.00% |

Cross-engine exact output agreement: 97.92% over 48 paired successes. Normalized agreement: 97.92%. Disagreements are retained in quality-agreement.json.

Initial SGLang auto-sized cache run: 33/48 (68.75%), before the shared fixed-cache configuration. Evidence: `results/raw/quality-sglang-sglang-20261220T194701629168.jsonl`.

### Quality-pass timing

These are the actual sequential quality pass requests, with SQL scoring between requests. The observed memory fractions differ and this data has no benchmark repetitions.

| Engine | Memory fraction | KV tokens | Output tok/s | TTFT p95 ms | TPOT p95 ms | E2E p95 ms |
| --- | --- | --- | --- | --- | --- | --- |
| vllm | 0.84 | 15824 | 28.74 | 199.27 | 37.02 | 2726.80 |
| sglang | 0.94 | 15824 | 22.73 | 228.46 | 59.10 | 3244.44 |

## T4. Main comparison

The reduced scope uses one short measured run per engine and concurrency, 5 measured requests per level. These are observed measurements without repetition bounds.

| Engine | Concurrency | Successful / measured | Output tok/s | Req/s | TTFT p50 ms | TTFT p95 ms | TPOT p50 ms | TPOT p95 ms | E2E p95 ms | Error % | Peak MiB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| sglang | 1 | 5/5 | 20.32 | 0.47 | 204.27 | 438.63 | 42.66 | 57.14 | 2544.40 | 0.00 | 7703.10 |
| vllm | 1 | 5/5 | 26.90 | 0.62 | 163.13 | 181.03 | 33.09 | 38.62 | 2292.26 | 0.00 | 7263.10 |
| sglang | 2 | 5/5 | 31.70 | 1.62 | 132.78 | 163.99 | 46.09 | 70.94 | 1407.93 | 0.00 | 7703.10 |
| vllm | 2 | 5/5 | 42.93 | 2.19 | 188.55 | 203.87 | 32.59 | 34.47 | 908.06 | 0.00 | 7263.10 |

## T5. Scorecard

Three-repetition ranking omitted at the user's reduced scope. T4 shows individual observed timings.

## T6. Prefix caching ablation

Ablation omitted at the user's reduced scope. Both short tests use prefix caching.

## T7. Resources

| Engine | Launch | Cold start (s) | KV capacity (tokens) | Peak measured VRAM (MiB) |
| --- | --- | --- | --- | --- |
| sglang | sglang-20261220T194701629168 | 164.82 | 15828 | Not measured |
| sglang | sglang-20261220T204009630885 | 183.14 | 15824 | Not measured |
| sglang | sglang-20261220T215244323871 | 189.22 | 15824 | 7703.10 |
| vllm | vllm-20261220T204515101681 | 181.22 | 15824 | Not measured |
| vllm | vllm-20261220T213524219018 | 175.14 | 15824 | 7263.10 |

## T8. Sequence limits and quantization

Sequence-limit and quantization experiments omitted at the user's reduced scope.

## Charts

![smoke-throughput.png](charts/smoke-throughput.png)

![smoke-ttft.png](charts/smoke-ttft.png)

![smoke-tpot.png](charts/smoke-tpot.png)

![smoke-latency-throughput.png](charts/smoke-latency-throughput.png)

![smoke-vram.png](charts/smoke-vram.png)

![smoke-kv-cache-capacity.png](charts/smoke-kv-cache-capacity.png)

## Findings

- vllm: 33/48 scored examples correct (68.75%).
- sglang: 33/48 scored examples correct (68.75%).
- Identical outputs on 47/48 paired requests (97.92%).
- At concurrency 1, the single short vllm run delivered 26.90 tokens/s vs 20.32 from sglang (32.33% higher).
- At concurrency 2, the single short vllm run delivered 42.93 tokens/s vs 31.70 from sglang (35.46% higher).
- vllm peak sampled VRAM across the short runs: 7263.10 MiB.
- sglang peak sampled VRAM across the short runs: 7703.10 MiB.

## Failures and observability

vllm: 22/22 panels with data.

Empty panels: none

sglang: 22/22 panels with data.

Empty panels: none

| Run | Observed failure |
| --- | --- |
| sglang-20261220T194335641085 | Command failed (125): ['docker', 'run', '-d', '--name', 'llmlab-sglang', '--gpus', 'all', '--ipc=host', '--network', 'llm-serving-lab', '-p', '127.0.0.1:8002:8000', '--mount', 'type=bind,source=<local-home>\\llm-serving-lab\\models\\merged,target=/model,readonly', '-e', 'HF_HUB_OFFLINE=1', '-e', 'TRANSFORMERS_OFFLINE=1', '--entrypoint', 'python', 'lmsysorg/sglang@sha256:a5e89fd879e37fe08dedf8f764c3a9af54a018350b5e316b73f4dea3942f1850', '-m', 'sglang.launch_server', '--model-path', '/model', '--host', '0.0.0.0', '--port', '8000', '--served-model-name', 'sql-3b', '--dtype', 'bfloat16', '--context-length', '1280', '--mem-fraction-static', '0.94', '--max-running-requests', '64', '--random-seed', '3407', '--enable-metrics', '--chunked-prefill-size', '1024', '--disable-prefill-cuda-graph', '--disable-decode-cuda-graph', '--max-prefill-tokens', '1024', '--schedule-policy', 'fcfs'] docker: Error response from daemon: Access is denied.  Run 'docker run --help' for more information    |
| sglang-20261220T204927318917 | sglang server exited before health check ValueError: Loaded weights leave no GPU memory for the KV cache under --mem-fraction-static=0.84. Raise --mem-fraction-static above 0.861 (minimum viable = 1 - (available - reserved)/pre = 0.8606, with 0.00 GB reserved for multimodal allocations and the draft KV ring). If using speculative decoding, draft weights are now counted. |
| vllm-20261220T194328053757 | Command failed (125): ['docker', 'run', '-d', '--name', 'llmlab-vllm', '--gpus', 'all', '--ipc=host', '--network', 'llm-serving-lab', '-p', '127.0.0.1:8001:8000', '--mount', 'type=bind,source=<local-home>\\llm-serving-lab\\models\\merged,target=/model,readonly', '-e', 'HF_HUB_OFFLINE=1', '-e', 'TRANSFORMERS_OFFLINE=1', '--entrypoint', 'vllm', 'vllm/vllm-openai@sha256:626d4b152473e627bf5e90e91e4e37a654e9e3701c27926e89acec55a6cc3c56', 'serve', '/model', '--host', '0.0.0.0', '--port', '8000', '--served-model-name', 'sql-3b', '--dtype', 'bfloat16', '--max-model-len', '1280', '--gpu-memory-utilization', '0.94', '--max-num-seqs', '64', '--seed', '3407', '--enable-prefix-caching', '--enable-chunked-prefill', '--max-num-batched-tokens', '1024', '--enforce-eager', '--scheduling-policy', 'fcfs', '--generation-config', 'vllm'] docker: Error response from daemon: Access is denied.  Run 'docker run --help' for more information    |
| vllm-20261220T194417437513 | vllm server exited before health check  |
| vllm-20261220T202441835542 | vllm server exited before health check (EngineCore pid=96) ERROR 12-20 20:25:39 [core.py:1808] ValueError: Free memory on device cuda:0 (6.75/7.93 GiB) on startup is less than desired GPU memory utilization (0.94, 7.46 GiB). Decrease GPU memory utilization or reduce GPU memory used by other processes. ValueError: Free memory on device cuda:0 (6.75/7.93 GiB) on startup is less than desired GPU memory utilization (0.94, 7.46 GiB). Decrease GPU memory utilization or reduce GPU memory used by other processes. RuntimeError: Engine core initialization failed. See root cause above. Failed core proc(s): {} |
| vllm-20261220T203856894993 | vllm server exited before health check (EngineCore pid=98) ERROR 12-20 20:39:56 [core.py:1808] ValueError: Free memory on device cuda:0 (6.75/7.93 GiB) on startup is less than desired GPU memory utilization (0.94, 7.46 GiB). Decrease GPU memory utilization or reduce GPU memory used by other processes. ValueError: Free memory on device cuda:0 (6.75/7.93 GiB) on startup is less than desired GPU memory utilization (0.94, 7.46 GiB). Decrease GPU memory utilization or reduce GPU memory used by other processes. RuntimeError: Engine core initialization failed. See root cause above. Failed core proc(s): {} |
| vllm quality | vllm server exited before health check |
| sglang quality | sglang server exited before health check |

## Caveats

Single RTX 5060 laptop GPU and WSL2/Docker environment. The selected 3B model differs from the 0.5B placeholder in the original task. Model size, memory pressure, launch/scheduling overhead, laptop thermals and a small held-out subset limit generalization. Native metric semantics and cache implementations may differ. Results are local measurements of one merged checkpoint. No submissions or weight uploads.

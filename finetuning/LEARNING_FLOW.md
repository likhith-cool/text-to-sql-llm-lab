# Start here — following the complete Text-to-SQL experiment

The central experiment compares Qwen2.5-0.5B-Instruct and Qwen2.5-Coder-3B-Instruct on the same filtered Spider sample. We train using 96 selected questions, score the same 48 held-out questions and take 24 optimizer steps per trained variant. The models use a 2,048-token maximum training context and a 1,536-token inference context with up to 160 new SQL tokens. We keep the seed, rank, accumulation and grouped rollout settings fixed. BIRD and the synthetic datasets remain available for other comparisons.

## 1. Read these files in order

| Order | File | What happens |
| --- | --- | --- |
| 1 | [`study.py`](study.py) | The complete experiment in five stages. Each training operation and evaluation has its own process, log and result. |
| 2 | [`projects/text2sql/study-3b.toml`](projects/text2sql/study-3b.toml) and [`runs/text2sql/all-methods-spider/config.toml`](results/text2sql/all-methods-spider/config.toml) | Model checkpoints and matched experiment budgets. |
| 3 | [`finetune_lab/data.py`](finetune_lab/data.py) | Read prepared SQLite examples, choose train/test subsets and hash database contents for reproducibility. |
| 4 | [`finetune_lab/tasks/text2sql.py`](finetune_lab/tasks/text2sql.py) | Build a schema-grounded prompt and gold SQL response, verify execution and construct preference negatives. |
| 5 | [`finetune_lab/models.py`](finetune_lab/models.py) | Load the pretrained model/tokenizer with Unsloth; attach or load LoRA updates when the chosen method requires them. |
| 6 | [`finetune_lab/training.py`](finetune_lab/training.py) | Construct objective-specific examples, create a TRL trainer, update parameters and save a model. |
| 7 | [`finetune_lab/benchmark.py`](finetune_lab/benchmark.py) | Generate SQL on held-out questions, execute candidate and reference queries, calculate metrics and save predictions. |
| 8 | [`report_study.py`](report_study.py) | Read measured metrics and training manifests, calculate before/after and model-to-model differences, export CSV and PDF. |
| 9 | [`verify_study.py`](verify_study.py) | Independently replay saved model predictions against the matched SQLite questions and check stored metrics. |

`finetune_lab/cli.py` handles the existing command-line interface and `finetune_lab/config.py` defines experiment recipes. The small root `study.py` script is the direct entry point for the complete experiment. Start there, then use the more detailed [code walkthrough](CODE_WALKTHROUGH.md) to study each module.

## 2. Trace one training example

```json
{
  "id": "example-1",
  "db_id": "bookshop",
  "schema": "CREATE TABLE books(id INTEGER, price REAL);",
  "question": "How many books cost more than 100?",
  "query": "SELECT COUNT(*) FROM books WHERE price > 100",
  "databases": ["sqlite/bookshop-0.sqlite"]
}
```

The prompt function combines schema and natural-language question. The target returns the correct SQL. The tokenizer turns the messages into token IDs. In SFT the trainer calculates the completion loss against the reference SQL, backpropagates and updates the trainable parameters. In evaluation the model generates a new completion with greedy decoding. The verifier executes both SQL queries and compares their results. The held-out example never participates in training.

```mermaid
flowchart TD
    A[Prepared Spider train rows] --> B[Schema + question prompt]
    P[Pretrained Qwen checkpoint] --> N[Baseline generation]
    N --> M[Execution accuracy + latency + VRAM]
    P --> S[Supervised tuning]
    B --> S
    S --> E[Evaluate SFT]
    S --> O[DPO / ORPO / KTO preference optimization]
    S --> R[GRPO / DAPO / GSPO verified reward]
    P --> C[Continued pretraining]
    C --> CS[CPT-SFT]
    O --> EO[Evaluate each preference adapter]
    R --> ER[Evaluate each reward adapter]
    C --> EC[Evaluate CPT]
    CS --> ECS[Evaluate CPT-SFT]
    E --> CMP[Comparison CSV and PDF]
    M --> CMP
    EO --> CMP
    ER --> CMP
    EC --> CMP
    ECS --> CMP
```

## 3. First: pretrained model and baseline metrics

The same pretrained weights are loaded at three storage precisions: 4-bit, 8-bit and BF16. No training occurs in this phase. `benchmark.generate` produces one greedy answer per held-out question. `score_predictions` computes execution accuracy, execution success, exact SQL match, generation length, latency, throughput and memory.

Example command for the existing 0.5B experiment:

```powershell
$p = ".\.venv\Scripts\python.exe"
& $p study.py --model 0.5b --methods base-4bit base-8bit base
```

## 4. Second: supervised fine-tuning and metrics

`models.load` attaches low-rank trainable matrices to the selected attention and MLP projections for adapter training. `training.build_examples` returns conversational prompt/completion records. `trainer_for` creates an SFT trainer using completion-only loss. After `trainer.train`, `train` saves the adapter or full checkpoint plus its settings, training time, memory and optimizer steps. The study immediately evaluates that saved checkpoint on the held-out questions.

| Method | Trainable weights | Base storage |
| --- | --- | --- |
| sft-qlora | LoRA adapter | 4-bit |
| sft-lora8 | LoRA adapter | 8-bit |
| sft-lora | LoRA adapter | BF16 |
| sft-full | Entire model | BF16 |

`cpt-qlora` instead builds plain schema/question/SQL text for causal language modeling. `cpt-sft` starts from that saved adapter and learns the explicit task response using ordinary SFT. Each stage gets an evaluation.

## 5. Third: preference optimization and metrics

Preferences begin from the same SFT-QLoRA adapter. `text2sql.rejected` produces a deliberately incorrect alternative and uses SQL verification to avoid treating an equivalent query as a negative. The record structures are:

```python
# DPO and ORPO
{"prompt": prompt, "chosen": correct_sql, "rejected": incorrect_sql}

# KTO, one record per labeled response
{"prompt": prompt, "completion": correct_sql, "label": True}
{"prompt": prompt, "completion": incorrect_sql, "label": False}
```

The actual representation wraps completions in assistant-role messages. DPO uses a reference-policy preference comparison. ORPO combines supervised and odds-ratio preference losses. KTO learns from individual desirable/undesirable labels with a reference adapter. Each model trains independently from the SFT parent and is evaluated immediately afterward. `stage_delta_pp` compares each result to its SFT parent; `native_delta_pp` compares it to the pretrained 4-bit baseline.

## 6. Fourth: reinforcement-style verified reward and metrics

GRPO, DAPO and GSPO produce candidate SQL directly from the current policy during training. The `verified_reward` function executes the candidate and assigns **1** for result equivalence and **0** otherwise. The grouped rewards determine relative advantage and update the trainable adapter.

- GRPO uses grouped relative reward loss.
- DAPO configures the token-normalized DAPO loss and asymmetric clipping.
- GSPO uses sequence-level policy ratios, repeated updates and asymmetric clipping within the GRPO trainer.

The trainer logs include generated lengths, rewards, reward variance and gradients. If all outputs in a group receive the same reward, that group supplies no relative reward preference. The study evaluates each completed reward adapter using the same held-out SQL sample.

The installed tokenizer requires setting its actual `padding_side` to `left` after trainer initialization; otherwise a conversational batch can remain right-padded despite a per-call override. This was checked with real tokenizer attention masks. The study records `rollout_padding_side` in corrected reward checkpoint manifests, keeps the original SQL measurements, and uses separate corrected 0.5B policy runs in the final comparison.

## 7. Fifth: compare the two models

The study already has the completed 0.5B experiment. For 3B, the runner uses cached model weights, constrains the PyTorch allocator to 7,700 MiB and tracks completion or memory failure for every attempted method. The full-parameter 3B variant is marked infeasible because BF16 weights and gradients alone exceed this GPU's physical memory. The GPU can run one method at a time, so each subprocess exits before the next method begins.

```powershell
& $p study.py --model 3b --bf16
# Rebuild the report separately whenever needed:
& $p report_study.py
& $p verify_study.py
```

The report includes real native and common BF16 inference results where available. Unavailable metrics are left blank. Existing successful artifacts with matching signatures are reused, so this command can resume after a stop. For one or more methods, pass `--methods` followed by their names. Train the parent SFT/CPT adapter before selecting an individual child method.

For an out-of-memory KTO run, `--kto-precompute --recompute` requests fixed-reference log-probability precomputation and full activation recomputation. The method's loss, batch size, examples and optimizer-step budget stay fixed. The study records the memory-saving configuration and measured results if it completes.

## 8. Open the generated results

- [PDF comparison](results/text2sql/two-model-study/text-to-sql-model-comparison.pdf)
- [Both models side-by-side CSV](results/text2sql/two-model-study/two-model-comparison.csv)
- [Detailed long-form metrics CSV](results/text2sql/two-model-study/comparison-detailed.csv)
- [3B execution status](results/text2sql/two-model-study/3b-status.json)
- [Saved score verification](results/text2sql/two-model-study/verification.json)
- [0.5B original detailed report](results/text2sql/all-methods-spider/all-methods-comparison.csv)

Each native result is linked to its `metrics.json` in the detailed CSV. The neighboring `predictions.jsonl` and `details.jsonl` contain per-question query output and scoring. `train.json` has the exact model settings, measured peak memory, parameter count, checkpoint size and training time. `trainer_history.json` records individual optimizer steps and loss/reward information. These are real measured local runs on a small selected Spider sample, and the benchmark report shows which 3B methods can complete under the configured memory limit.

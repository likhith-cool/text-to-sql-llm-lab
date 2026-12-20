# Text-to-SQL experiments

For the controlled 0.5B versus 3B comparison, start at [LEARNING_FLOW.md](../../LEARNING_FLOW.md) and run the root `study.py` script. It evaluates the pretrained model, each trained checkpoint, preference methods and verified-reward methods on matched Spider subsets, and saves the comparison PDF and CSVs.

Train Qwen2.5-0.5B-Instruct to generate one SQLite query from a natural-language question and schema. The built-in synthetic test uses two held-out database schemas, with two independently populated SQLite files for each schema. Its query families cover filters, joins, counts, aggregates, ordering, and limits. Real public datasets provide a stronger generalization test.

## Spider 1.0

Download and extract the official release. Pass the directory containing `train_spider.json`, `dev.json`, and `database/`. The local report uses the release's dev examples. [Spider 1.0 dataset](https://yale-lily.github.io/spider)

```powershell
$p = ".\.venv\Scripts\python.exe"
& $p -m finetune_lab --project text2sql prepare --source spider --input C:\path\to\spider
& $p -m finetune_lab --project text2sql --data data/text2sql/spider --profile benchmark matrix base base-4bit sft-qlora sft-lora
& $p -m finetune_lab --project text2sql --data data/text2sql/spider --profile benchmark matrix sft-lora8 sft-full cpt-sft dpo orpo kto grpo
```

The SQL grader computes case- and whitespace-normalized exact match, execution success, and result equivalence across the configured SQLite snapshots. With a top-level `ORDER BY` in the reference, it compares ordered rows. Other examples compare row multisets, including duplicates. The grader uses read-only connections, a statement authorizer, and limits on execution time and returned data. Reference failures are counted, and execution accuracy reports its denominator. For Spider leaderboard reporting, use the benchmark's own evaluation protocol. [Spider evaluation](https://yale-lily.github.io/spider#evaluation)

## Public comparisons on BIRD

**BIRD Mini-Dev 2026 SQLite** has 500 examples and a public leaderboard. Generate SQL with local weights and use BIRD's evaluator for the comparable execution accuracy score. The BIRD site requests a pull request and a publicly available resource for Mini-Dev leaderboard updates. Its separate **Single Trained Model** track is a useful comparison for a 0.5B checkpoint. The BIRD team runs hidden-test scoring through its submission process. [BIRD leaderboard and test submissions](https://bird-bench.github.io/) · [Mini-Dev release and official evaluator](https://github.com/bird-bench/mini_dev)

Use the matching 2026 dataset and evaluator files, including the `mini_dev_sqlite_gold.sql` file for the official score. Download `mini_dev_sqlite.jsonl` and the SQLite databases following the release instructions. The `--databases` folder should contain `<db_id>/<db_id>.sqlite`. The importer retains the question, schema, and published evidence in the prompt and reserves the entire dataset for evaluation. [BIRD Mini-Dev dataset files](https://huggingface.co/datasets/birdsql/bird_mini_dev/tree/main/data)

```powershell
& $p -m finetune_lab --project text2sql prepare --source bird --input C:\bird\sqlite\mini_dev_sqlite.jsonl --databases C:\bird\sqlite\dev_databases
& $p -m finetune_lab --project text2sql --data data/text2sql/spider --profile benchmark matrix base-4bit sft-qlora sft-lora --eval-data data/text2sql/bird --context 4096
```

The model commands print the location of `metrics.json`. Pass the sibling `predictions.jsonl` file to the exporter for each model. Keep `--profile benchmark` to generate all examples.

```powershell
$predictions = "C:\path\to\predictions.jsonl"
& $p -m finetune_lab --project text2sql --data data/text2sql/bird export-bird $predictions --out runs/bird/sft-qlora.json
```

Use the exported file as `predicted_sql_path` in BIRD's SQLite evaluator. The official evaluator compares sets of rows and uses its own timeouts. Use its EX result for public comparisons and report the model, dataset release, SQLite dialect, evidence setting, and one greedy candidate per question. [Official BIRD evaluation script](https://github.com/bird-bench/mini_dev/blob/main/evaluation/run_evaluation.sh)

If you want a team to score predictions online, **SQL-IQ** accepts a ZIP through its GitHub submission process and runs its own execution evaluation. Its task files use their own IDs and schema. For cloud compute with uploaded model weights, **Hugging Face Jobs** can run an evaluator you supply and Hugging Face can display submitted scores. These are separate workflows. [SQL-IQ submission instructions](https://sql-iq.github.io/SQL-IQ/submission.html) · [Hugging Face Jobs](https://huggingface.co/docs/hub/en/jobs) · [Hugging Face evaluation results](https://huggingface.co/docs/hub/en/eval-results)

## Bring your own data

Put `train.jsonl` and `test.jsonl` in one folder. Each line needs `id`, `db_id`, `question`, `schema` as SQLite DDL, `query`, and `databases` as a nonempty list of SQLite paths. Paths may be relative to that folder. Use disjoint database IDs across splits and keep the database files available at their original locations.

```powershell
& $p -m finetune_lab --project text2sql prepare --source jsonl --input C:\path\to\labeled-sql
```

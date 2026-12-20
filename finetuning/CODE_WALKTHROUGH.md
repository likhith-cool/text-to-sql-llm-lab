# Understanding the Unsloth fine-tuning lab

**December 20, 2026 experiment update.** All 12 SQL training variants have now completed on the same 96-question Spider training sample and 48-question held-out sample. The suite includes three baseline precision settings and 25 evaluations. See the [all-methods comparison CSV](results/text2sql/all-methods-spider/all-methods-comparison.csv) for the current before-and-after results, including the common BF16 inference comparison. The `base-8bit` baseline, allocated and reserved memory measurements, and p95 latency were added after the December 19 source tour below. Its original line ranges and experiment status describe that earlier snapshot.

This guide follows the project from the command you type to the weights and benchmark results written to disk. It covers every project-owned Python source file, every configuration field, the seven tests, the dataset formats and the experiment recipes. Line ranges refer to the source files as they stood when this guide was written on December 19, 2026. Adjacent lines that form one Python expression are explained together. Blank lines separate logical sections and have no runtime effect.

Start at the beginning if you are learning fine-tuning for the first time. For a particular function, jump to its file in the [source tour](#source-tour) and open the matching lines in your editor.

## 1. What are we building?

A pretrained language model is a function that converts input tokens into a probability distribution for the next token. The SQL training pipeline uses a question-and-schema formatter and an execution-based answer checker.

- **Text to SQL.** The model reads the database schema and a natural-language question. It generates SQL. SQLite executes the query and the lab compares the returned rows with the reference query.

The important components and their ownership are shown in this diagram.

```mermaid
flowchart TD
    A["PowerShell: python -m finetune_lab"] --> B["__main__.py → cli.py"]
    B --> C["config.py + project TOML"]
    B --> D["data.py"]
    D --> E["tasks/text2sql.py"]
    C --> F["training.py"]
    D --> F
    E --> F
    F --> G["models.py: Unsloth + PEFT"]
    G --> H["TRL trainer"]
    H --> I["Local adapter and train.json"]
    I --> J["benchmark.py: generate"]
    C --> J
    D --> J
    J --> K["Task scorer"]
    K --> L["predictions.jsonl, details.jsonl, metrics.json"]
    L --> M["comparison.csv"]
```

The Python source defines the experiment. Hugging Face Transformers supplies the language-model and tokenizer APIs. PyTorch manages tensors, GPU computation and gradients. Unsloth patches the model and training routines for memory and speed. PEFT creates and manages the small trainable adapters. TRL supplies the supervised, preference and reinforcement-learning trainers. The lab calls those libraries rather than implementing a Transformer or optimizer from scratch.

## 2. The concepts you need before reading the code

| Term | Meaning in this project |
| --- | --- |
| Model checkpoint | A saved set of learned model parameters, plus configuration and tokenizer information. A repository name selects the model and a pinned revision selects the version. |
| Token | A piece of text mapped to an integer. A word can use multiple tokens. The model input is a sequence of these integers. |
| Chat template | The tokenizer's recipe for encoding system, user and assistant messages into the exact format expected by a model. |
| Logits | Raw model scores, one per vocabulary token at each position. Softmax turns the scores into probabilities. |
| Forward pass | The model predicts next-token scores from the token sequence. |
| Supervised loss | A penalty for predicting tokens other than the known target. In task SFT, the intended loss covers the completion. |
| Backpropagation | Computes how changing each trainable parameter would change the loss. |
| Optimizer | Converts those gradients into parameter updates. This code uses 8-bit AdamW optimizer state. |
| Learning rate | The scale of an optimizer update. The recipes use rates such as 0.0002 for SFT. |
| Batch size | Number of examples processed together. Most trainers use one example per device per microbatch. |
| Gradient accumulation | Combines gradients from several microbatches before an optimizer update. With batch size one and accumulation four, an ordinary SFT step covers four examples on our single GPU. |
| Epoch | One pass through the selected training dataset. A positive max_steps sets an optimizer-step stopping budget. |
| Context length | Total tokens available for prompt plus continuation. max_new_tokens controls the maximum generated continuation. |
| VRAM | GPU memory used by weights, activations, optimizer state, temporary tensors and inference cache. Our measured peak numbers are PyTorch allocated memory in MiB. |
| Seed | An integer used to initialize random sampling and model-related random operations. It helps reproducibility. |
| Adapter | A smaller set of trained parameters attached to the base model. Saving an adapter lets us reuse the original base weights. |
| Train and test | Training examples contribute to optimization. Held-out test examples measure performance after training and should stay outside the training labels. |

### LoRA and QLoRA

Imagine one layer has a weight matrix W. Full fine-tuning changes W itself. LoRA freezes W and learns two small matrices A and B whose product is an update to W.

`W_effective = W + (alpha / r) * B @ A`

For a 2,048-by-2,048 matrix, full training can update 4,194,304 weights. A rank-8 LoRA update needs 2,048 × 8 + 8 × 2,048 = 32,768 trainable values for that matrix. The project injects LoRA into seven types of linear projections in the attention and feed-forward layers.

QLoRA combines low-rank adapters with a frozen quantized base. The project has 4-bit QLoRA, 8-bit LoRA and BF16 LoRA variants. In all three, the supervised training target is the same. Quantization concerns weight storage, while BF16 in the trainer controls supported computation precision. The adapter is saved separately as a safetensors file. See the [PEFT LoRA guide](https://huggingface.co/docs/peft/main/en/conceptual_guides/lora) and [TRL SFT trainer](https://huggingface.co/docs/trl/v0.29.0/en/sft_trainer).

### One example through the system

A synthetic SQL row could contain a question, a schema, a reference query and paths to two databases. These values are illustrative.

```json
{
  "id": "bookshop-example",
  "db_id": "bookshop",
  "question": "How many books have a score of at least 50?",
  "schema": "CREATE TABLE books (id INTEGER PRIMARY KEY, score INTEGER);",
  "query": "SELECT COUNT(*) FROM books WHERE score >= 50",
  "databases": ["sqlite/bookshop-0.sqlite", "sqlite/bookshop-1.sqlite"]
}
```

1. The SQL task combines the schema and question into a user message and adds a system message.
2. The target comes from the reference query. The training code packages the target as an assistant message.
3. The tokenizer converts the conversation into integers and the trainer computes the loss on the completion tokens.
4. With QLoRA, gradients update the inserted adapter parameters. The base stays frozen.
5. For held-out evaluation the model receives the task prompt and generates a fresh answer using greedy decoding.
6. SQLite runs the generated and reference queries on the configured snapshots. Equivalent results earn credit even when the SQL strings differ.


## 3. Which fine-tuning methods did we actually experiment with?

All 15 recipes have completed SQL evaluation on the same 96-question Spider training sample and 48 held-out questions. The 12 trained variants have stored checkpoints and training manifests. Three recipes are untrained baselines. The full comparison contains native precision and common BF16 inference results, elapsed time, allocated and reserved GPU memory, exact match and execution accuracy.

| Recipe | Objective and weight update |
| --- | --- |
| base, base-4bit, base-8bit | Untrained Qwen2.5-0.5B-Instruct at BF16, 4-bit and 8-bit |
| sft-qlora, sft-lora8, sft-lora | Supervised fine-tuning with different frozen base weight precisions |
| sft-full | Supervised full-parameter fine-tuning |
| cpt-qlora, cpt-sft | Domain continued pretraining and a follow-up task SFT stage |
| dpo, orpo, kto | Preference learning using SQL responses and verified negatives |
| grpo, dapo, gspo | Grouped verified-reward learning with execution-based rewards |

The original synthetic test reached 100% execution accuracy with adapter SFT, compared with 61.7% for the 4-bit baseline. On the controlled Spider sample, the native 4-bit baseline scored 11/48 (22.92%), QLoRA scored 16/48 (33.33%), and BF16 LoRA scored 18/48 (37.5%). Under common BF16 inference, the 8-bit LoRA trained adapter scored 19/48 (39.58%). The full updated results are saved in [all-methods comparison CSV](results/text2sql/all-methods-spider/all-methods-comparison.csv). These are measured results for the stated subsets.

The earlier architecture pilot compared the original 0.5B model and Qwen2.5-Coder-3B-Instruct on 48 matched Spider held-out examples.

| Architecture pilot arm | Spider execution accuracy |
| --- | --- |
| Original 4-bit base | 11/48 |
| Original base trained on synthetic data | 13/48 |
| Original base trained on public data | 17/48 |
| Larger 4-bit base | 27/48 |
| Larger base trained on public data | 36/48 |

The Coder model's pilot training peak was about 4.54 GiB. The original full BIRD run scored 1/500 with the official evaluator. The matched BIRD sample gave 0/48 for the original synthetic adapter and 1/48 for the Spider-trained Coder adapter. BIRD is an evaluation-only dataset.

- [Original SQL benchmark CSV](results/text2sql/synthetic/benchmark/seed-3407/comparison.csv)
- [SQL architecture comparison](runs/architecture-pilot/text2sql/pilot-comparison.csv)
- [BIRD official full-run score](runs/bird/sft-qlora-official-ex.txt), [matched BIRD sample](runs/architecture-pilot/bird-transfer/comparison.csv), and [dataset audit](runs/architecture-pilot/dataset-audit.json)

## 4. What every folder is for

| Location | Contents |
| --- | --- |
| [README.md](README.md) | Overall setup, commands, method registry explanations and reporting workflow. |
| [projects/text2sql/README.md](projects/text2sql/README.md) | SQL dataset input format, Spider workflow, SQL grading and BIRD export. |
| projects/ | Default SQL TOML configuration with the model and experiment budgets. |
| finetune_lab/ | The authored Python application. |
| finetune_lab/tasks/ | The task-specific prompts, targets, sample datasets and verifiers. |
| tests/ | CPU-only checks for the application's scoring, input construction and report generation. |
| data/ | Prepared JSONL datasets, SQLite files and downloaded releases. data/text2sql/spider-pilot is the later filtered Spider dataset. |
| runs/ | Generated checkpoints, training history, evaluation predictions, metrics and comparison reports. The architecture-pilot subfolder also contains two SQL override TOMLs used for the controlled comparison. |
| .venv/ | Python 3.12 virtual environment and installed dependencies. |
| .cache/ | Project-local Triton and TorchInductor runtime caches used for GPU work. |
| unsloth_compiled_cache/ | Automatically generated Unsloth trainer and kernel code. |
| __pycache__/ | Python bytecode generated from imported modules. |

Our study scope is the project-owned source code, tests, config and guides. Installed third-party libraries and their generated caches are external implementations and runtime artifacts.

## Source tour

The source descriptions below follow the order of the code. The source tour includes line ranges for the original snapshot and updated function descriptions for the SQL-only modules. Study one file at a time by opening it beside the matching section.

### pyproject.toml

This file describes the Python package so packaging tools such as uv and setuptools can recognize it. [Open source](pyproject.toml)

- **Lines 1–3.** The build-system table selects setuptools (version 68 or later) as the dependency for building the package and names its build backend.
- **Lines 4–8.** The project table supplies the distribution name, version and short description.
- **Lines 9–10.** The author declares Python 3.11 or later and an empty mandatory dependency list. This lets the CPU-only parts of the lab be imported without installing CUDA packages. We run it with the existing Python 3.12 environment.
- **Lines 11–13.** The setuptools package-discovery table includes the finetune_lab package and its subpackages.

### requirements-gpu.txt

The GPU environment is installed separately from the lightweight package. [Open source](requirements-gpu.txt)

- **Line 1.** The comment reminds the reader to install CUDA PyTorch from the index named in the root README first.
- **Line 2.** The Unsloth requirement pins release 2026.12.8 and the extra corresponding to CUDA 12.8 and Torch 2.10.0.
- **Line 3.** The TRL requirement pins the trainer library to 0.29.0.
- **Line 4.** The Transformers requirement pins the model and tokenizer library to 5.5.0.

### .gitignore

Git ignore patterns cover the virtual environment, caches and large generated experiment files when the project is under version control. [Open source](.gitignore)

- **Line 1.** Ignores the local virtual environment directory.
- **Line 2.** Ignores the project cache directory.
- **Line 3.** Ignores generated Python bytecode directories at any depth.
- **Line 4.** Ignores setuptools egg-info metadata directories.
- **Line 5.** Ignores the data directory at the repository root.
- **Line 6.** Ignores the generated runs directory at the repository root.

### projects/text2sql/config.toml

The default training and inference budget for text-to-SQL. [Open source](projects/text2sql/config.toml)

- **Line 1.** Selects the text2sql task implementation.
- **Line 2.** Selects the original 0.5B Qwen instruction checkpoint by repository name.
- **Line 3.** Pins the base model revision so repeated runs resolve the intended weights.
- **Line 4.** Allows 1,024 tokens per training sequence by default.
- **Line 5.** Caps evaluation generations at 160 new tokens.
- **Line 6.** Caps reward-learning completions at 128 tokens.
- **Line 7.** Sets LoRA rank to eight. Its scaling factor in models.py becomes alpha = 16.
- **Line 8.** Accumulates gradients across four microbatches before a normal optimizer update.
- **Line 9.** Sets two generated responses per prompt for the policy-learning recipes.
- **Lines 10–11.** Opens the smoke profile table after the common settings.
- **Line 12.** Selects up to 32 training examples.
- **Line 13.** Scores a fixed 12-example held-out subset.
- **Line 14.** Limits smoke training to two optimizer steps.
- **Lines 15–16.** Opens the larger benchmark profile table.
- **Line 17.** Selects up to 1,500 training examples. If the source has fewer, the whole available training split is selected.
- **Line 18.** A zero evaluation limit selects the full held-out split.
- **Line 19.** A max_steps value of -1 lets the trainer use the configured single epoch instead of a positive explicit step budget.



### finetune_lab/__init__.py

The package initializer. [Open source](finetune_lab/__init__.py)

- **Line 1.** This file is empty apart from whitespace. It declares the directory as a conventional Python package and introduces no import-time work.

### finetune_lab/__main__.py

The entry point used when Python runs the package with -m. [Open source](finetune_lab/__main__.py)

- **Lines 1–2.** Imports the main function from the sibling cli module. A leading dot identifies a relative package import.
- **Line 3.** Checks Python's special __name__ variable. It equals __main__ when this module is the entry point.
- **Line 4.** Calls main() and raises SystemExit with its return code. PowerShell sees zero as success and one as failure.

### finetune_lab/config.py

Centralizes configuration and the trainable methods. [Open source](finetune_lab/config.py)

- `PROJECTS` and `PROFILES` define the accepted task and runtime budgets. `Budget` stores the train/evaluation limits and optimizer step count.
- `Settings` stores the checkpoint identity and revision, context and completion limits, LoRA rank, gradient accumulation and grouped generation count. `Settings.load` reads the TOML, selects the requested profile, checks the task and validates all constraints before GPU work begins.
- `Experiment` stores the objective, weight precision, learning rate and optional parent checkpoint. `EXPERIMENTS` lists the three baselines and all twelve trained SQL recipes. Each uses the same task-facing interface.
- `POLICY_OBJECTIVES` selects the grouped reward trainers. `CORE` gives the default four-method matrix. `experiments_for` checks the project and returns available recipes. `training_order` adds required parent stages before their children and avoids duplicate runs.

### finetune_lab/io.py

Shared low-level file helpers. These are responsible for consistent serialization, atomic file replacement and reproducibility fingerprints. [Open source](finetune_lab/io.py)

- **Lines 1–5.** Imports the hash library, JSON encoder/decoder, filesystem operations, temporary-file support and Path.
- **Lines 6–9.** read_json reads one complete UTF-8 document and decodes it into Python objects.
- **Lines 10–14.** read_jsonl iterates through a UTF-8 text file, skips blank lines and returns a list containing one decoded object for each nonblank line.
- **Lines 15–18.** write_text creates the destination's parent directory (including missing ancestors) and begins a text-save operation.
- **Lines 19–23.** Creates a UTF-8 temporary file in the destination directory with explicit newline handling. The temporary file stays on disk when its handle closes. The function records its Path and writes the complete text there.
- **Lines 24–27.** Uses os.replace to publish the complete file in one move, replacing an older file if present. The finally block removes any leftover temporary file, including after an exception.
- **Lines 28–31.** write_json serializes with readable indentation, Unicode characters and a trailing newline. allow_nan=False rejects nonstandard NaN and Infinity JSON values.
- **Lines 32–35.** write_jsonl encodes each object on its own line and concatenates them before using the common text writer.
- **Lines 36–40.** digest serializes a Python object with sorted dictionary keys, UTF-8 encodes it and produces a SHA-256 hex string. Identical serialized content yields the same fingerprint.
- **Lines 41–45.** file_digest opens actual file bytes and hashes them with SHA-256. The lab uses this on referenced SQLite databases to detect changed database content.

### finetune_lab/cli.py

The command-line dispatcher. argparse turns PowerShell arguments into named Python values. A matrix launches separate Python processes for each training and evaluation stage so GPU allocations can be released when a child exits. [Open source](finetune_lab/cli.py)

- **Lines 1–5.** Imports argument parsing, JSON formatting, subprocess creation, Python runtime information and paths.
- **Lines 6–11.** Imports the evaluation module, registry and profile helpers, dataset loader and preparation functions, GPU doctor, and training entry point. Heavy GPU libraries are imported lazily by those modules.
- **Lines 12–15.** Starts parser() and creates the top-level argument parser with a user-facing description.
- **Lines 16–17.** Registers project and profile options with allowed values and defaults text2sql and smoke.
- **Lines 18–20.** Registers optional paths for an override TOML, a prepared training dataset and the output runs folder.
- **Lines 21–22.** Defines seed 3407 by default and makes a subcommand mandatory. The chosen name is stored in args.command.
- **Lines 23–24.** Registers the doctor and methods commands for diagnostics and recipe discovery.
- **Lines 25–28.** Registers prepare with a source, input location and optional database directory. SOURCES supplies the union of possible source names and the data module later checks that the project supports the selected one.
- **Lines 29–30.** Registers train and accepts a registry name as the method to train.
- **Lines 31–33.** Registers evaluate with a method and adds its common inference options.
- **Lines 34–37.** Registers matrix, accepts any number of method names and an optional --all switch, then adds evaluation options.
- **Lines 38–41.** Registers compare with an optional metrics root, output path and benchmark-ID filter.
- **Lines 42–45.** Registers score for existing predictions. An output directory is required and a label defaults to external.
- **Lines 46–47.** Registers demo, which generates scorer fixtures with an optional custom artifact directory.
- **Lines 48–51.** Registers export-bird, requiring a predictions file and an output file, then returns the fully configured parser.
- **Lines 52–57.** Defines the inference options shared between evaluate and matrix. --eval-data changes the held-out source, --context changes generation context, and --inference chooses native weight precision or BF16.
- **Lines 58–61.** emit prints a human-readable JSON object. ensure_ascii=True makes special characters safe to display even on older Windows console encodings.
- **Lines 62–67.** check_names calculates the allowed methods for the task and uses a set difference to detect invalid names. The walrus operator := assigns the difference and tests whether it is nonempty in one statement.
- **Lines 68–71.** Starts run_matrix. If --all is supplied, chooses the entire registry for the task. Otherwise uses the provided names or CORE.
- **Lines 72–74.** Rejects the combination of --all and explicit names, then checks task compatibility.
- **Lines 75–80.** Constructs a command list containing the exact running Python interpreter, -m finetune_lab and all common project, profile, seed, dataset and run options. Appends a TOML override if present. This keeps child commands in the same virtual environment.
- **Lines 81–85.** Builds the inference options that should be forwarded only to evaluation children.
- **Lines 86–90.** Tracks failed methods in a set and iterates the dependency-aware training order. Skips baseline training because original base weights already exist.
- **Lines 91–92.** If a parent method previously failed, or a separate train subprocess exits with a nonzero status, marks this method as failed. The *command syntax expands the list into the child argument list.
- **Lines 93–95.** Evaluates each requested method once using dict.fromkeys to remove duplicates while retaining order. Skips failed training methods and records an unsuccessful evaluation exit code.
- **Lines 96–98.** When at least one metrics file exists anywhere below the seed directory, builds the CSV and JSON comparison and prints the CSV location.
- **Lines 99–101.** Reports failed experiment names to standard error and returns exit code one if any failed, zero otherwise.
- **Lines 102–106.** Starts main, parses argument values and takes the selected subcommand from the result. An optional argv list permits programmatic testing.
- **Lines 107–109.** Derives data/<project>/<source> when there is no override, defaulting to synthetic. Derives runs/<project>/<data-name>/<profile> and a seed-3407 style subdirectory.
- **Lines 110–114.** Handles doctor inside a try. It prints the diagnostic object and returns failure only if the object contains an error key.
- **Lines 115–117.** Handles methods. The dictionary comprehension maps every supported name to the attributes of its Experiment dataclass and emits it without loading a GPU model.
- **Lines 118–120.** Handles prepare by forwarding the project, source and input/output paths to the dataset preparation function.
- **Lines 121–124.** Handles compare. Uses the explicit --root or the run directory, writes a comparison using the specified output stem and prints the number of result rows.
- **Lines 125–129.** Handles BIRD export. Opens the prepared text2sql dataset, validates and formats predictions, and prints the count and output path.
- **Lines 130–132.** Loads the selected TOML settings for the remaining commands and dispatches matrix to its orchestration function.
- **Lines 133–134.** Checks task compatibility for train or evaluate method names before any GPU work.
- **Lines 135–139.** Handles evaluate. Opens the requested evaluation dataset or training dataset's test split, chooses the context override or training context, and rejects any context that leaves no space beyond the generation token budget.
- **Lines 140–145.** Calls benchmark.evaluate with the selected protocol, then displays the saved metrics path and task-specific accuracy, number of examples and context-overflow count. Returns success.
- **Lines 146–151.** Opens the training dataset for the remaining branches. For train, rejects base methods and trains each required stage in order, emitting its metadata.
- **Lines 152–153.** For score, calls benchmark.replay with a real existing predictions file, custom label and output.
- **Lines 154–158.** For demo, creates gold and deliberately incomplete fixture runs and writes their comparison CSV and JSON.
- **Lines 159–162.** Returns success for handled commands. Expected filesystem, value, runtime, import or type exceptions are reported with their class and message on standard error and return failure. Other exception types can propagate for debugging.

### finetune_lab/data.py

Prepares SQL datasets and checks split isolation. [Open source](finetune_lab/data.py)

- The imports supply random sampling, database-ID validation, staging directories, dataclasses, paths, JSON and hash helpers, and SQL task functions. `SOURCES` lists synthetic, Spider, BIRD and custom JSONL input.
- `Data.open` checks the dataset manifest task and source, then resolves the root. `split` loads a named JSONL file, rejects an empty split and applies deterministic seeded sampling when necessary. `fingerprint` hashes the input rows and every referenced database file, detecting changes in the actual data.
- `bird_rows` reads the release in order, checks each database ID, caches schemas, retains evidence, reference SQL and exact per-question database paths, and stores the original release index for the official export.
- `validate` requires `id`, `question`, `db_id`, `query`, `schema` and existing SQLite paths. It rejects duplicate IDs, missing held-out data, and database IDs that appear in both train and test.
- `prepare` verifies source-specific input requirements, stages a new dataset in a temporary directory, and rejects overwriting an existing dataset. Spider loads the original release; BIRD creates an evaluation-only dataset; custom JSONL resolves database paths; synthetic creates local schemas and examples. It validates the rows, writes each split and the manifest, and publishes the prepared folder by renaming it.

### finetune_lab/tasks/__init__.py

The package contains the SQL task module. Training and evaluation import `text2sql` directly and call its prompt, target, score, reward and data functions. [Open source](finetune_lab/tasks/__init__.py)

### finetune_lab/tasks/text2sql.py

Combines SQL prompt formatting, a small SQL tokenizer, restricted SQLite execution, result comparison, preference negatives, synthetic databases and Spider import. The code uses SQLite execution to measure task correctness. [Open source](finetune_lab/tasks/text2sql.py)

- **Lines 1–8.** Imports caching, deterministic random sampling, regexes, the built-in SQLite library, timing, Counter multisets, a connection-closing context manager and filesystem paths.
- **Lines 9–12.** Imports the shared JSON reader and defines the SQL instruction. It asks for one read-only SQLite query and avoids explanatory text in the result.
- **Lines 13–16.** Compiles a regular expression for SQL lexical tokens. The alternatives match line and block comments, escaped single- and double-quoted strings, backtick/bracket identifiers, word identifiers, numeric tokens and individual nonwhitespace symbols. This is lexical normalization for scoring, with SQLite itself responsible for interpreting the query.
- **Line 17.** Compiles a regex that matches an entire fenced SQL or SQLite code block, including surrounding whitespace. IGNORECASE accepts the language tag in different case and DOTALL lets the captured query span lines. The hex escape x60 represents the backtick character.
- **Lines 18–20.** Defines a 0.35-second per-query progress deadline, maximum 20,000 returned rows and approximately 4,000,000 bytes of returned values. Large operations can fail under the local grader's limits.
- **Lines 21–29.** Creates an immutable set of allowed SQLite function names by concatenating the adjacent strings, splitting on whitespace and wrapping in frozenset. It admits common arithmetic, string, time, JSON, aggregate and window functions. SQLite may still reject a permitted function name if the installed engine lacks it.
- **Lines 30–36.** prompt formats schema, blank line, question and optional published evidence from the row. Returns the system and user chat messages. The gold query remains in the dataset target field.
- **Lines 37–40.** target returns the reference SQL from the labeled row.
- **Lines 41–44.** corpus formats schema, question and reference query as ordinary text for continued pretraining.
- **Lines 45–49.** clean strips surrounding formatting. If the entire prediction matches the fence regex, extracts the captured SQL. Otherwise retains the trimmed prediction.
- **Lines 50–57.** tokens returns a normalized list from regex matches. Quoted tokens preserve their original spelling and case, other tokens are lowercased and comment tokens are excluded. This allows case and whitespace insensitive comparisons with meaningful string literals preserved.
- **Lines 58–63.** Starts ordered(), which detects a top-level ORDER BY. Maintains a parenthesis depth and previous top-level token while iterating normalized tokens.
- **Lines 64–67.** Increments depth when an opening parenthesis is found and decrements at a closing parenthesis, tracking nesting.
- **Lines 68–71.** Returns true if ORDER BY occurs at depth zero. Other tokens only become the previous token when depth is zero. Exits false when a top-level ordering clause is absent.
- **Lines 72–79.** Defines SQLite's authorizer callback. SELECT, table reads and recursion are permitted. Function calls must use a name in the whitelist. The default decision denies other operations, such as destructive statements or attachments.
- **Lines 80–83.** connect builds an absolute file URI with mode=ro for read-only access and passes uri=True to SQLite. The 0.2-second connection timeout relates to waiting for a database lock.
- **Lines 84–91.** verify_query sets a 16,384-character length cap and checks that the lexical token list begins with SELECT or WITH. WITH allows common table expressions. The SQLite authorizer and single-statement API impose further restrictions.
- **Lines 92–98.** restrict enables SQLite's query-only mode, disables trusted-schema behavior, sets an individual SQLite value-size limit of one million bytes and prevents attaching additional database files.
- **Lines 99–101.** Computes a monotonic-clock deadline, registers a progress handler that returns a nonzero value once the deadline passes (checked every 1,000 SQLite instructions), and installs the authorizer.
- **Lines 102–107.** execute verifies text, opens a read-only connection using a context manager that closes it afterward, and installs all restrictions.
- **Lines 108–112.** Accumulates returned records into a list and estimates their combined size. Strings use four bytes per character as a conservative estimate, byte values their length and other values eight bytes.
- **Lines 113–116.** Raises an error if returning another row would exceed the row limit or the size estimate is too large. Otherwise appends each record, then returns the list of row tuples.
- **Lines 117–124.** is_read_query provides a lightweight validation function for export. It checks the candidate, opens the restricted SQLite connection and asks SQLite to compile it with EXPLAIN.
- **Lines 125–127.** Catches SQLite or validation errors and returns false. Returns true if the compilation passed. This validates a read-only executable statement shape, while actual result correctness is checked by execution scoring.
- **Lines 128–132.** Caches results for up to 64 reference (path, query) calls with lru_cache and delegates reference execution to execute(). This saves repeated CPU work when the same gold query is scored several times during a process.
- **Lines 133–139.** comparable_tokens obtains normalized tokens, removes a trailing semicolon if present and returns them for normalized exact match.
- **Lines 140–144.** Starts score. Cleans the model text and obtains the reference SQL from the dataset row.
- **Lines 145–150.** Initializes normalized exact match by comparing token sequences. Initializes execution correctness and execution success to false. Resolves each referenced SQLite snapshot path.
- **Lines 151–155.** Attempts to compute the gold result on every snapshot. If a reference raises a SQLite or validation error, records reference_error and sets execution_accuracy to None. The report excludes None from the accuracy denominator.
- **Lines 156–159.** Attempts to execute the candidate on every snapshot. On a failure, returns the existing metrics with the prediction_error text.
- **Lines 160–161.** If references failed but the candidate executed, records execution success. Reference correctness stays undefined.
- **Lines 162–167.** Pairs reference and predicted row lists with strict zip. If the reference has top-level ORDER BY, requires the ordered lists to match for every snapshot. Otherwise uses Counter equality for multisets, so row order can differ but duplicate counts must match. Returns the computed correctness and successful execution status.
- **Lines 168–171.** reward returns one for verified execution correctness and zero for failures, incorrect results or unusable references. This is the SQL reward consumed during policy learning.
- **Lines 172–176.** rejected prepares candidate negative responses for preference learning. Removes trailing whitespace and semicolons from the reference and constructs an empty-result wrapper, a NULL query and a zero query.
- **Lines 177–181.** Scores each proposed negative and returns the first that executes successfully yet produces an incorrect result. If all fail that test, returns None so the trainer can drop the row.
- **Lines 182–190.** schema_for opens the supplied SQLite file read-only and queries sqlite_schema for table DDL statements, excluding system tables, ordered by name. Strips trailing semicolons, restores one per table and joins the definitions with newlines.
- **Lines 191–202.** Defines eight artificial domains. Each five-item tuple contains a database ID, item table name, owner table name, singular item noun and singular owner noun. Different table names and nouns represent the same basic schema design.
- **Lines 203–206.** Starts fixtures() and unpacks a domain. The underscore placeholders discard the two singular nouns for this database creation function.
- **Lines 207–211.** Constructs two CREATE TABLE statements. The owners table has id, name and region. The items table has id, title, owner_id foreign-key reference, score and year.
- **Lines 212–217.** Initializes a list of database paths and creates two variants. Names each SQLite file by domain and variant, ensures its directory exists and seeds a separate random generator using that name.
- **Lines 218–223.** Opens the writable fixture database, uses one context manager for closing and another for transaction commit/rollback, creates the schema and inserts nine owners. The values use rotating regions.
- **Lines 224–228.** Inserts 80 items with generated titles, a random owner from 1 through 9, score from 10 through 100 and year from 2000 through 2025. executemany uses SQL placeholders to pass each tuple of values.
- **Lines 229–230.** Records each relative SQLite path and returns the schema and the two snapshot paths.
- **Lines 231–238.** Starts synthetic() with train and test lists. Loops through the eight domains, creates their databases and assigns the first six to training and the last two to evaluation.
- **Lines 239–242.** Builds 60 question/query pairs per domain. divmod(example,6) yields a numeric variant (0–9) and one of six template indices. Computes a threshold, year and top-k limit from the variant.
- **Lines 243–244.** Template one asks for a count above a minimum score using COUNT(*) with a WHERE predicate.
- **Lines 245–246.** Template two asks for titles in a year, ordered alphabetically using WHERE and ORDER BY.
- **Lines 247–248.** Template three selects the top k scores, sorts descending by score and ascending by title to break ties, then applies LIMIT.
- **Lines 249–251.** Template four joins owners and items on their key, filters score with greater-than, then groups by owner id and name to obtain counts.
- **Lines 252–253.** Template five asks for the average score from a year onward, using AVG and a greater-than-or-equal year filter.
- **Lines 254–257.** Template six requests distinct owner names based on a joined item table with year and score conditions. The template list is indexed by kind to choose the relevant pair.
- **Lines 258–262.** Appends a standardized example with a deterministic ID, domain, schema, paths for both SQLite snapshots, question and reference SQL. Returns the two splits. Six domains × 60 rows yields 360 train rows. Two domains × 60 equals 120 test rows.
- **Lines 263–268.** Starts spider(), resolves the supplied dataset path and initializes the split list and schema cache.
- **Lines 269–274.** Maps Spider's train_spider.json to training and dev.json to the local test split. Enumerates source rows, obtains and validates each database ID.
- **Lines 275–277.** Finds <root>/database/<db_id>/<db_id>.sqlite and caches each database's actual table definitions.
- **Lines 278–283.** Appends the standardized Spider row with stable split-specific ID, schema, single absolute database path, question and gold query. Stores and returns both splits.

### finetune_lab/models.py

The interface between the experiment and GPU model libraries. The load() function is the shared entry point for training and inference. [Open source](finetune_lab/models.py)

- **Lines 1–6.** Imports utilities for checking library availability, environment variables, platform information, runtime version information, installed package-version metadata and paths.
- **Lines 7–10.** Imports the Settings type and defines the seven targeted projection names. q_proj, k_proj and v_proj form the attention query, key and value, o_proj maps attention outputs, and gate_proj, up_proj and down_proj form the gated feed-forward network.
- **Lines 11–15.** Starts package_versions() with an empty dictionary and visits the main experiment dependencies.
- **Lines 16–20.** Attempts to get the installed version of each package, recording None if it is missing. Returns the version dictionary, which is embedded in experiment provenance.
- **Lines 21–26.** Starts runtime(), checks whether the unsloth module is installed, provides an actionable error when absent and imports FastLanguageModel. Unsloth imports before torch and Transformers usage so its optimizations can be installed.
- **Lines 27–33.** Imports PyTorch, checks that CUDA is available and that the GPU supports BF16, then returns the Unsloth loader and torch module. CPU-only tasks avoid this function.
- **Lines 34–38.** Starts doctor() and builds a diagnostic result with Python version, executable path, platform and installed package versions.
- **Lines 39–42.** Tries to initialize the GPU runtime and records CUDA version, device name and the device-zero total memory converted from bytes to rounded MiB.
- **Lines 43–45.** If runtime initialization raises an exception, records its text as an error. Returns the diagnostic dictionary to the CLI.
- **Lines 46–51.** Starts the main load() function. Accepts the validated Settings object, the weight representation choice and the random seed.
- **Lines 52–57.** The bare asterisk makes the remaining parameters keyword-only. training selects the mode, checkpoint optionally identifies an existing saved model or adapter, logits requests raw logits for preference trainers, and context optionally overrides the sequence length.
- **Lines 58–59.** Sets UNSLOTH_RETURN_LOGITS in this Python process. The installed Qwen Unsloth forward pass reads this flag. The initial implementation passed a return_logits argument to the loader and the installed Qwen constructor rejected it, so this line is the compatibility correction.
- **Lines 60–64.** Loads the runtime, imports the Transformers seed helper, initializes its randomness and identifies whether a supplied checkpoint contains a full model.
- **Lines 65–67.** Calls FastLanguageModel.from_pretrained. Full saved models load from their local checkpoint path with no remote revision. Adapter and baseline loads use the configured base repository and pinned revision.
- **Lines 68–71.** Selects 4-bit, 8-bit or 16-bit frozen-weight representation according to the experiment. The full_finetuning flag activates full parameter updating for a full-weight training run.
- **Lines 72–73.** Sets the requested context or configured training length and uses BF16 computation dtype.
- **Lines 74–78.** Disables vLLM-backed fast_inference in this lab, keeps the exact configured model repository, disables trusting repository-supplied Python code, and maps the complete model to GPU zero. Returns a loaded model and tokenizer.
- **Lines 79–84.** If the model is an adapter-based run and we are training or loading a saved adapter, inserts LoRA modules using PEFT through Unsloth. Uses rank r, alpha=2r, the seven target projections, zero LoRA dropout, no bias training, Unsloth gradient checkpointing and the chosen seed.
- **Lines 85–90.** For an adapter checkpoint, imports PEFT helpers, reads saved adapter weight tensors on CPU and assigns them to the freshly created default adapter.
- **Lines 91–92.** Rejects an adapter when its weight names are unexpected or LoRA weights are missing from the loaded checkpoint, which can indicate model or adapter-rank incompatibility.
- **Lines 93–96.** For inference, activates Unsloth's inference mode and calls model.eval() to set evaluation behavior. Returns model, tokenizer and torch for callers.
- **Lines 97–102.** chat_ids uses the tokenizer's chat template to format and tokenize the conversation, adds an assistant-generation prefix when generating=True, requests a dictionary and returns input_ids only.
- **Lines 103–106.** peak_mib reports the maximum PyTorch allocated GPU bytes since the last reset divided by 2^20, rounded to one decimal. This tracks PyTorch-managed allocations and measures a different quantity from total device memory consumed by the process.

### finetune_lab/training.py

Shapes training rows for each objective, chooses a TRL trainer, trains or reuses the corresponding checkpoint, and saves a reproducibility manifest. Follow this file closely if you want to understand fine-tuning implementation. [Open source](finetune_lab/training.py)

- **Lines 1–7.** Imports finite-number checks, filesystem operations, seeded random sampling, staging directories, elapsed-time measurement, dataclass-to-dictionary conversion and paths.
- **Lines 8–13.** Imports registry settings and policy objective names, the Data interface, IO helpers, model loading and memory measurement functions, and the SQL task functions.
- **Lines 14–15.** Names the three preference objectives that construct explicit negative responses.
- **Lines 16–19.** assistant wraps a string in a list containing a chat assistant-role dictionary, the common conversational completion representation.
- **Lines 20–26.** Starts build_examples and prepares the output example list, mapping from question IDs to reference rows, and counters of rows dropped for length or missing rejected answers.
- **Lines 27–30.** For each selected training row, generates its chat prompt, reads the reference SQL target, and wraps the chosen response as an assistant message.
- **Lines 31–33.** For GRPO/DAPO/GSPO, counts prompt tokens including a generation prefix and adds room for rollout tokens. Constructs a training record with the prompt and question ID. The ID lets the reward function recover the reference when a new completion arrives.
- **Lines 34–37.** For continued pretraining, creates domain text plus end-of-sequence token, estimates the length with direct tokenization and produces a record with the text field.
- **Lines 38–40.** For the remaining objectives, counts the full prompt plus known chosen response and creates the conversational prompt/completion record. Preference branches can replace it below.
- **Lines 41–43.** Drops and counts an example when its complete token budget exceeds max_length. continue moves to the next dataset row.
- **Lines 44–48.** For DPO, ORPO and KTO, asks the task to produce a rejected completion. If there is no usable negative, increments the appropriate counter and drops that row.
- **Lines 49–52.** Wraps the negative in an assistant-role message and checks its combined prompt length too. This avoids clipping a preference pair to an incomplete target.
- **Lines 53–56.** For KTO, appends two separate records with the same prompt. An individually labeled desirable response has label=True and the undesirable response has label=False. continue skips the shared append path.
- **Line 57.** For pairwise DPO or ORPO, replaces the record with a prompt and the chosen/rejected assistant completions.
- **Lines 58–59.** Appends the record and records the original row by question ID. The reference map is consumed by the policy reward function.
- **Lines 60–61.** Shuffles the KTO labeled examples deterministically to mix the positive and negative records.
- **Lines 62–64.** Requires at least two records for policy or KTO methods and at least one for all other training objectives. Returns examples, reference rows and drop counts.
- **Lines 65–71.** Starts trainer_for, lazily imports the Hugging Face Dataset class and converts the prepared list of dictionaries into a dataset. Constructs common trainer arguments containing the model, tokenizer as processing_class and train_dataset, then reads the requested objective.
- **Lines 72–75.** For DPO, lazily imports DPOConfig and DPOTrainer and constructs a trainer with the common parameters, maximum token length and beta=0.1. DPO favors the relative probability of the chosen over the rejected response against reference-policy behavior. The pinned TRL library handles reference initialization using its defaults.
- **Lines 76–80.** For ORPO, imports the experimental trainer, sets maximum length and beta=0.1 and constructs it with the same examples. ORPO combines supervised target learning with preference based on the odds of good and bad responses.
- **Lines 81–87.** For KTO, imports the experimental trainer, loads a frozen copy of the parent adapter named reference, activates the default trainable adapter, builds KTOConfig and tells the trainer which adapter names are the model and reference. KTO uses the desirable/undesirable labels constructed above.
- **Lines 88–91.** For a policy objective, imports GRPO trainer and configuration and defines verified SQL reward.
- **Lines 92–97.** Defines a reward callback. For each generated assistant completion, finds the original reference row via example_id, extracts the content and calls the task score and reward functions. strict=True requires one ID for every completion. Extra trainer-provided keyword arguments are accepted for compatibility.
- **Lines 98–104.** Selects algorithm-specific settings from a dictionary. GRPO uses its named loss. DAPO selects the DAPO token loss, increases the upper clipping threshold to 0.28 and masks truncated completions. GSPO uses GRPO plumbing with sequence-level importance sampling ratios, lower epsilon 0.0003, upper epsilon 0.0004 and two training iterations per generated batch. These are teaching configurations of the pinned trainer.
- **Lines 105–110.** Creates GRPOConfig by expanding the common and policy-specific dictionaries. Uses the configured number of samples per prompt and rollout cap, local Transformers generation (use_vllm=False), zero KL coefficient, sampling temperature 0.8 and preservation of extra dataset columns so example_id remains usable. Passes the verified reward callback to GRPOTrainer.
- **Lines 111–117.** For SFT and CPT, imports SFTConfig and SFTTrainer. Sets maximum length, disables explicit example packing, uses completion-only loss for task SFT, permits full text loss for continued pretraining, and supplies the tokenizer's end-of-sequence token. Constructs the supervised trainer.
- **Lines 118–124.** Starts train(), resolves the recipe, rejects baseline training, and chooses the seeded training subset from the prepared Data.
- **Lines 125–128.** Locates the parent run directory and its model checkpoint when required, reads its train.json if necessary, and captures installed dependency versions.
- **Lines 129–132.** Builds a configuration dictionary including all settings, seed, experiment name and specification, selected dataset fingerprint, source name and dependency versions.
- **Lines 133–137.** For a child stage, checks that its parent was created with the same settings, seed, selected data, source and package versions. Records the parent's signature so pipeline provenance includes the precise starting run.
- **Lines 138–144.** Hashes this configuration to form the run signature. Chooses root/<method> as the final output directory. If that directory exists, reads its metadata and checks signature and presence of the model directory. Matching runs are reused and conflicts raise an error.
- **Lines 145–148.** Creates the seed directory and a temporary staging directory within it. Makes an inner result directory for the new run.
- **Lines 149–154.** Loads the base model and optional parent checkpoint in training mode. Requests logits for preference methods, builds examples and chooses microbatch size two for KTO or one for other objectives.
- **Lines 155–158.** Starts the common training configuration. Sets the staging output directory, per-device batch size, gradient accumulation, one epoch and the profile's max_steps override.
- **Lines 159–160.** Uses the per-recipe learning rate, cosine scheduler with zero warmup steps, AdamW with 8-bit optimizer state, BF16 computation and matching trainer/data seeds.
- **Lines 161–163.** Disables external report integrations, requests logging every step, disables periodic checkpoint saving, enables gradient checkpointing and uses zero DataLoader worker processes. Gradient checkpointing recomputes some activations to trade compute for lower memory use.
- **Lines 164–166.** Synchronizes queued GPU operations, resets the peak allocation counter and starts a high-resolution wall-clock timer. Model loading occurs before this time measurement.
- **Lines 167–170.** Constructs the configured trainer, invokes its train() method, waits for GPU work and records elapsed seconds. The library implements the forward pass, objective loss, backward pass, optimizer updates and scheduling.
- **Lines 171–172.** Reads the peak allocated GPU memory and counts parameters whose requires_grad attribute is true, which identifies the currently trainable weights.
- **Lines 173–179.** Defines the staging model directory. A full training recipe saves the trainer model. Adapter recipes reactivate the default adapter, record the base revision in its PEFT config and save only that named adapter using safe tensor serialization.
- **Line 180.** Saves the corresponding tokenizer files alongside the weights so the same tokenizer/chat template configuration is available later.
- **Lines 181–184.** Creates the training manifest with signature, configuration, number of examples used, original selected question count, drop counters, completed optimizer steps, trainable parameter count, elapsed time and peak allocated memory.
- **Lines 185–186.** Adds the parent's pipeline time to this stage's elapsed time and takes the maximum of the two peak allocations. This accounts for multistage training costs.
- **Lines 187–189.** Measures the total size of the saved checkpoint files in MiB, records the GPU device name and closes the manifest dictionary.
- **Lines 190–191.** Copies all trainer log-history entries into ordinary dictionaries, replacing non-finite float values with None so valid JSON can be saved.
- **Lines 192–194.** Writes trainer_history.json and train.json in the staging directory, then renames the complete result directory to the final method location.
- **Line 195.** Returns the completed metadata object to the command-line dispatcher.

### finetune_lab/benchmark.py

Runs the held-out model predictions, checks their answers, measures latency and throughput, writes evaluation artifacts, and exports the full BIRD predictions. The benchmarking code is also usable in CPU replay mode. [Open source](finetune_lab/benchmark.py)

- **Lines 1–8.** Imports CSV serialization, in-memory text streams, filesystem operations, statistics, temporary directories, timers, dataclass conversion and paths.
- **Lines 9–14.** Imports experiment definitions, the prepared Data interface, shared IO and hashing functions, model loading and memory functions, and the SQL task utilities.
- **Lines 15–19.** Defines execution correctness, execution success and normalized SQL exact match.
- **Lines 20–25.** Starts score_predictions. Builds a dictionary mapping each prediction ID to its record and rejects duplicate IDs by comparing dictionary size with the input list size.
- **Lines 26–27.** Finds expected IDs that are absent and raises an error naming the first missing one. This scorer accepts extra unique IDs in a replay file and uses the requested rows only.
- **Lines 28–33.** Loops through the expected examples in dataset order, retrieves each prediction and computes its task-specific score. Merges the generated record with the score fields.
- **Lines 34–38.** Starts a summary dictionary. For every task metric, gathers defined entries and calculates their arithmetic mean rounded to six places. Booleans count as one or zero. A metric with no defined entries is None. The metric_n field stores the actual denominator.
- **Lines 39–40.** Collects all measured per-example latencies that exist and sums generated token counts. Missing token counts contribute zero.
- **Lines 41–45.** Adds expected example count, number of unusable reference queries, number of context overflows and number of generations that reached the token cap.
- **Lines 46–49.** Computes arithmetic mean and median latency in milliseconds. Throughput is total generated tokens divided by the sum of generation durations in seconds. Multiplying by 1,000 converts the recorded milliseconds. Returns undefined values if timing data are missing.
- **Line 50.** Returns the summary metrics and one per-example detail record for each expected row.
- **Lines 51–56.** Starts generate() and loads the base model plus optional trained checkpoint in inference mode with the selected weights, seed and generation context.
- **Lines 57–60.** Selects the task, initializes the prediction list, resets GPU peak-memory statistics and initializes whether the one-token warm-up has happened.
- **Lines 61–63.** Enters torch.inference_mode() so evaluation creates no autograd tracking of gradients. For each held-out row, uses the task prompt and the tokenizer to obtain input token IDs with an assistant generation prefix.
- **Lines 64–67.** When prompt tokens plus the full completion budget exceed context, appends an empty prediction with over_context status and skips generation. The empty prediction remains part of the score.
- **Lines 68–73.** Builds a batch-of-one tensor of tokens on the model device, an all-ones attention mask and a generation-argument dictionary. Uses greedy decoding, configured maximum new tokens, the tokenizer's pad ID with EOS fallback, and the key-value cache.
- **Lines 74–76.** Performs a single one-new-token warm-up before the first actual generation and marks the model as warmed up. That reduces first-call initialization effects in measured latencies.
- **Lines 77–81.** Synchronizes the GPU and starts a timer. Runs model.generate, selects the first batch item and slices away the input prompt at len(ids), synchronizes again and converts elapsed seconds into milliseconds.
- **Lines 82–85.** Counts newly generated tokens and reads the configured EOS token or tokens. Marks a token cap hit if the model exhausted max_new_tokens and the last token is not EOS.
- **Lines 86–90.** Decodes only the continuation, strips special tokens, and appends the example ID, generated text, latency, prompt and completion token counts and generated or token_limit status.
- **Lines 91–93.** Prints progress every 25 records with immediate flushing. Returns predictions and GPU metrics for this generation pass.
- **Lines 94–100.** Starts save_evaluation(), creates the final parent directory and a temporary .eval- staging directory on the same filesystem.
- **Lines 101–104.** Writes predictions.jsonl and details.jsonl. Combines experiment identity, metrics and optional training metadata into a result object and writes metrics.json.
- **Lines 105–106.** Renames the completed inner staging directory to the final evaluation path and returns the result.
- **Lines 107–113.** Starts evaluate(), reads the recipe and obtains the requested test subset. Initializes training metadata and checkpoint to None, suitable for a baseline.
- **Lines 114–121.** For a trained recipe, reads its train.json, checks the complete settings and seed against the request, resolves the checkpoint directory and verifies that the directory exists.
- **Lines 122–123.** Selects the recipe's own precision in native mode and keeps full checkpoints in their full-weight path. Other precision-controlled inference loads use BF16. Computes the fingerprint of the evaluation rows and database files.
- **Lines 124–128.** Constructs the full benchmark protocol including task, dataset source, exact dataset fingerprint, generation context, max_new_tokens, greedy decoding, inference mode, base model, pinned revision and installed packages.
- **Lines 129–132.** Constructs identity from the protocol, its SHA-256 benchmark ID, experiment name, seed, weight precision and saved training signature. All methods with the same protocol share the benchmark ID, while their method-specific fields identify the actual evaluated run.
- **Lines 133–138.** Chooses root/<method>/evaluations/<source>-<short benchmark ID>. If that directory already exists, reads metrics.json and compares every identity field. Matching results are reused, conflicting identities raise an error.
- **Lines 139–141.** Otherwise generates fresh predictions, grades them through score_predictions, merges the GPU generation metrics into the task metrics and saves the evaluation. Returns the destination and metrics object.
- **Lines 142–147.** Starts replay() by selecting the requested test rows. If an existing predictions file was supplied, reads it. The replay path does not require loading a language model.
- **Lines 148–153.** For fixture mode, retrieves the task's gold target for every example. If mock=True, sets every third prediction starting at index zero to the empty string.
- **Lines 154–157.** Labels the evaluation fixture or replay accordingly and builds a protocol with task, dataset, dataset fingerprint and mode. The experiment name comes from the provided label and the seed field is None.
- **Lines 158–159.** Grades the selected rows using the common scorer and writes the resulting evaluation directory without a training manifest.
- **Lines 160–167.** Starts report(), recursively finds metrics.json files, decodes them all, optionally filters to matching benchmark-ID prefixes and raises an error when the selection is empty.
- **Lines 168–175.** Defines the explicit output columns including identity, task accuracy metrics, error counts, latency, throughput, allocated inference/training memory, training records/steps/time, pipeline totals, trainable parameters, checkpoint size and device name.
- **Lines 176–179.** For each metrics object, builds a flat row by taking each requested field from evaluation metadata or, when it is missing, its training metadata. Unavailable metrics, such as training seconds for an untouched baseline, become None.
- **Lines 180–184.** Sorts by benchmark ID, experiment and seed. Creates a text stream, writes the specified CSV header and writes the flat rows.
- **Lines 185–187.** Writes comparison.csv and comparison.json based on the output name and returns the number of result rows.
- **Lines 188–193.** Starts export_bird. Requires a dataset marked as BIRD and reads the entire held-out split. Export is designed for the full release.
- **Lines 194–198.** Loads predictions, maps them to IDs and checks duplicates and exact ID-set equality with the full BIRD split. A subset export raises an error describing the need for the full benchmark.
- **Lines 199–200.** Defines the official tab-delimited separator between the candidate SQL and database identifier and creates the export dictionary.
- **Lines 201–205.** Iterates the release's original row order, cleans each predicted query and checks that it contains no reserved separator and passes read-query validation. Invalid or unsafe candidates are replaced by INVALID_SQL. The output key is the release index and the value combines candidate SQL, separator and database ID.
- **Lines 206–207.** Writes the BIRD JSON payload and returns its number of records. The upstream BIRD evaluator runs separately on this file.

### tests/test_lab.py

Seven CPU-only tests exercise the SQL workflow without loading a GPU model. [Open source](tests/test_lab.py)

- `SQLTests.setUp` creates a temporary database containing B, A, A. Its score helper calls the production SQL evaluator. The first test verifies unordered and ordered result equivalence while preserving duplicates. The second verifies normalized exact match and Markdown fence handling. The third verifies that write operations, multi-statement SQL and extension loading fail while the fixture rows remain intact. The fourth verifies BIRD release-order export, evidence, invalid predictions and missing prediction handling.
- `StubTokenizer` exposes a deterministic token-count stand-in. `RecipeTests.test_teaching_recipes_build_sql_training_data` prepares SQL examples and verifies every available training objective, including pair format, KTO labels, rollout IDs and stage order.
- `test_replay_generates_comparable_reports` checks that gold and intentionally incomplete SQL fixtures produce comparable reports, correct accuracy values and an error for missing predictions.
- The rollout padding test simulates a tokenizer ignoring the padding keyword and verifies that the guard temporarily applies left padding and restores the training tokenizer state.
- The final `if __name__ == '__main__'` block allows running the test module directly.

## 5. The architecture-pilot configuration files

The two SQL TOMLs under `runs/architecture-pilot/configs` reuse the default field structure.

| File | Base model | Revision | Training context |
| --- | --- | --- | --- |
| [text2sql-original.toml](runs/architecture-pilot/configs/text2sql-original.toml) | Qwen2.5-0.5B-Instruct | 7ae5576 | 2560 |
| [text2sql-coder-3b.toml](runs/architecture-pilot/configs/text2sql-coder-3b.toml) | Qwen2.5-Coder-3B-Instruct | 488639f | 2560 |

Both configurations select `text2sql`, a 160-token evaluation completion budget, 128 rollout tokens, rank eight, gradient accumulation four and two policy generations. The pilot smoke profile selects 96 training examples, 48 evaluation examples and 24 optimizer steps. The benchmark profile retains the 1,500-example cap and full held-out split.

The SQL architecture pilot used `--context 1536` for matched Spider generation and `--context 4096` for BIRD. The filtered Spider dataset has 6,906 eligible training rows after excluding 80 rows with BIRD database overlap, six repeated held-out questions and eight within-database duplicates. See the [dataset audit](runs/architecture-pilot/dataset-audit.json).

## 6. How to read every fine-tuning objective

All objectives consume tokens from the same model family. The important distinctions are which weights change, what supervised or generated records the trainer sees, and which loss is minimized. The exact TRL implementation can be found in the installed library used by the project.

### SFT and continued pretraining

Supervised fine-tuning learns from an example with a known desired completion. Imagine the tokenizer gives the model a question and database schema for a count query. During training the correct completion tokens are supplied as the labels, one token at a time through causal language-model prediction. The negative log of the probability assigned to each expected token contributes to the supervised loss.

`loss ≈ -mean(log probability of each target token)`

The gradient changes the trainable parameters so the correct continuation is more likely next time. For task training, masking prompt tokens means the label penalty applies to the answer continuation. Continued pretraining instead uses the domain question/schema/answer text as a token sequence and applies causal language modeling across that sequence. In CPT-SFT, the second stage starts from the trained CPT adapter.

The project delegates this work to [TRL's SFT trainer](https://huggingface.co/docs/trl/v0.29.0/en/sft_trainer).

### Preference methods

For a question asking for a count of books, the chosen response could be `SELECT COUNT(*) FROM books` and the rejected response a query returning an incorrect count. An SFT trainer uses the correct target. Preference learners use the relationship between positive and negative examples.

- DPO tries to increase the relative preference for the chosen answer compared with a rejected answer and a reference-policy distribution.
- ORPO combines supervised target learning with a term that encourages a more favorable odds ratio for chosen than rejected completion.
- KTO uses examples with individual desirable or undesirable labels, including the binary labels constructed in training.py. Its objective uses a reference comparison and a prospect-theory-inspired formulation.

These are distinct objectives implemented as different trainer choices in the lab. Their example-record construction has CPU test coverage and their actual SQL trainer runs are recorded in the comparison CSV. See the [DPO trainer](https://huggingface.co/docs/trl/v0.29.0/en/dpo_trainer), [TRL paper index](https://huggingface.co/docs/trl/v0.29.0/en/paper_index), and the local trainer implementations corresponding to the installed TRL version.

### GRPO, DAPO and GSPO

Policy learning obtains new examples from the model itself during training.

1. Pick a training question.
2. Sample the configured number of completions from the current policy.
3. Run the task scorer and convert each outcome to a reward.
4. Compute a relative learning signal from the rewards in the group.
5. Apply the policy loss through gradients to update the trainable parameters.

The SQL verifier awards exactly 1 for verified execution correctness and 0 otherwise. Groups with differing rewards supply a relative learning signal. If all completions receive the same reward, the group supplies no reward-based preference.

DAPO and GSPO use the same local rollout-and-verification architecture in the lab. DAPO alters how the loss is normalized across completion tokens and uses asymmetric clipping. The GSPO teaching recipe computes policy ratios at the complete sequence level and uses repeated updates and asymmetric clipping. All of these recipes use a small group of two, with the context and completion-length budgets from the configuration. The full research algorithms can contain additional training procedures beyond the specific settings of these teaching recipes. See [the pinned TRL GRPO trainer documentation](https://huggingface.co/docs/trl/v0.29.0/en/grpo_trainer).

### Reading the GRPO result we actually got

Open the [SQL GRPO trainer history](results/text2sql/all-methods-spider/seed-3407/grpo/trainer_history.json) alongside the [all-methods comparison](results/text2sql/all-methods-spider/all-methods-comparison.csv). Inspect `reward`, `reward_std`, `frac_reward_zero_std` and `grad_norm` across the optimizer steps. Groups with tied rewards provide no relative reward signal, even when the overall reward rate is positive. The saved SQL GRPO checkpoint scored 16/48 at native precision in this controlled experiment.

## 7. Reading the files produced by one training run

A seeded training run has this structure.

```text
runs/text2sql/synthetic/smoke/seed-3407/
    sft-qlora/
        model/
            adapter_model.safetensors
            adapter_config.json
            ... tokenizer files ...
        train.json
        trainer_history.json
        evaluations/
            synthetic-dfe26abe229c/
                predictions.jsonl
                details.jsonl
                metrics.json
    comparison.csv
    comparison.json
```

The suffix under evaluations is derived from the actual benchmark protocol. A different evaluation dataset, model revision, context, completion budget, inference mode or dependency version generates a different benchmark ID. Compare methods using compatible protocols and dataset samples. The architecture pilot's SQL comparison CSV also preserve model and training-dataset labels when we deliberately compare different base models and training sources.

| Generated item | Meaning |
| --- | --- |
| dataset.json | Task, source and counts of prepared examples. |
| train.jsonl | One labeled training record per line. |
| test.jsonl | One held-out evaluation record per line. |
| *.sqlite | Real SQLite tables on which SQL answers can be executed. |
| adapter_model.safetensors | The learned adapter tensors saved by PEFT. They load with the matching base model. |
| adapter_config.json | Rank, target layers, base model identity and other PEFT adapter metadata. |
| tokenizer files | Tokenizer vocabulary, chat formatting and special-token configuration. |
| train.json | Run signature, settings, dependency versions, fingerprint of selected training data, number of steps, elapsed training time, model size and memory metrics. |
| trainer_history.json | Individual trainer progress and objective-specific metrics. For supervised runs it includes loss and learning-rate information. Reward runs can include reward statistics and other rollout information. |
| predictions.jsonl | Model-generated output strings, token counts, example IDs and generation timing. |
| details.jsonl | Those same selected examples enriched with score flags and execution errors. |
| metrics.json | Aggregates, denominators, complete evaluation identity, performance measurements and training manifest. |
| comparison.csv and comparison.json | Flattened tables assembled by report() from evaluation metrics. |
| dataset-audit.json | Results of our inspection of synthetic and public-data sources, including template counts, removed rows and pilot label checks. |
| runs/bird/sft-qlora.json | The full 500-row BIRD formatted prediction export. |
| runs/bird/sft-qlora-official-ex.txt | The upstream evaluator's original full-run result. |

For SQL, `execution_success_rate` reports how often a prediction executes, `execution_accuracy` measures equivalent results, and `normalized_exact_match` measures normalized SQL text equality. These answer different research questions. Examine these metrics and the per-example execution outcomes.

The BIRD subset comparison later used the upstream execution function with its 30-second timeout so the two models were scored over the same 48 examples. The local grader uses a 0.35-second execution deadline, compares ordered results when the reference has top-level ORDER BY and otherwise preserves duplicate row counts. The official BIRD evaluator has its own scoring and timeout rules. That is why BIRD's official score and local execution accuracy can differ.

## 8. Trace a complete command yourself

Run these CPU-only commands from the project root, using the existing Python 3.12 environment.

```powershell
$labPython = ".\.venv\Scripts\python.exe"
& $labPython -m finetune_lab --project text2sql methods
& $labPython -m unittest discover -s tests
```

A smoke experiment uses the configured model and synthetic SQL dataset. The matrix runs each required training stage, evaluates held-out queries and saves a comparison. Matching existing run signatures allow reuse of the saved model and metrics.

```powershell
& $labPython -m finetune_lab --project text2sql --profile smoke matrix base-4bit sft-qlora
```

For the saved controlled experiment, open `runs/text2sql/all-methods-spider/config.toml` and `runs/text2sql/all-methods-spider/all-methods-comparison.csv`. The CSV contains native and common BF16 metrics for every method. Use the root README and SQL project guide for additional commands.

import math
import os
import random
import tempfile
import time
from dataclasses import asdict
from functools import wraps
from pathlib import Path

from .config import EXPERIMENTS, POLICY_OBJECTIVES, Settings
from .data import Data
from .io import digest, read_json, write_json
from .models import chat_ids, load, package_versions, peak_mib, peak_reserved_mib
from .tasks import text2sql

PREFERENCE_OBJECTIVES = ("dpo", "orpo", "kto")


def assistant(content: str) -> list[dict]:
    return [{"role": "assistant", "content": content}]


def ensure_left_padded_rollouts(tokenizer):
    """Honor the requested padding even when Unsloth changes the tokenizer state."""
    apply_template = tokenizer.apply_chat_template

    @wraps(apply_template)
    def tokenize(*args, **kwargs):
        if kwargs.get("padding_side") != "left":
            return apply_template(*args, **kwargs)
        previous = tokenizer.padding_side
        tokenizer.padding_side = "left"
        try:
            batch = apply_template(*args, **kwargs)
            if kwargs.get("return_tensors") == "pt" and not batch["attention_mask"][:, -1].all():
                raise ValueError("A generated rollout prompt was right-padded")
            return batch
        finally:
            tokenizer.padding_side = previous

    tokenizer.apply_chat_template = tokenize


def build_examples(settings, objective, rows, data, tokenizer, seed):
    """Turn labeled SQL rows into records appropriate for one training objective."""
    examples = []
    reference_rows = {}
    dropped = {"too_long": 0, "no_rejected_answer": 0}
    for row in rows:
        prompt = text2sql.prompt(row)
        target = text2sql.target(row)
        chosen = assistant(target)
        if objective in POLICY_OBJECTIVES:
            length = len(chat_ids(tokenizer, prompt, generating=True)) + settings.rollout_tokens
            sample = {"prompt": prompt, "example_id": row["id"]}
        elif objective == "cpt":
            text = text2sql.corpus(row) + tokenizer.eos_token
            length = len(tokenizer(text, add_special_tokens=False)["input_ids"])
            sample = {"text": text}
        else:
            length = len(chat_ids(tokenizer, prompt + chosen, generating=False))
            sample = {"prompt": prompt, "completion": chosen}
        if length > settings.max_length:
            dropped["too_long"] += 1
            continue
        if objective in PREFERENCE_OBJECTIVES:
            negative = text2sql.rejected(row, data.root)
            if negative is None:
                dropped["no_rejected_answer"] += 1
                continue
            rejected = assistant(negative)
            if len(chat_ids(tokenizer, prompt + rejected, generating=False)) > settings.max_length:
                dropped["too_long"] += 1
                continue
            if objective == "kto":
                examples.extend([{"prompt": prompt, "completion": chosen, "label": True},
                                 {"prompt": prompt, "completion": rejected, "label": False}])
                continue
            sample = {"prompt": prompt, "chosen": chosen, "rejected": rejected}
        examples.append(sample)
        reference_rows[row["id"]] = row
    if objective == "kto":
        random.Random(seed).shuffle(examples)
    if len(examples) < (2 if objective in POLICY_OBJECTIVES or objective == "kto" else 1):
        raise ValueError(f"Too few training examples after filtering: {dropped}")
    return examples, reference_rows, dropped


def trainer_for(settings, spec, model, tokenizer, examples, references, data, common, checkpoint):
    """Choose the TRL trainer and its objective-specific settings."""
    from datasets import Dataset

    kwargs = {"model": model, "processing_class": tokenizer, "train_dataset": Dataset.from_list(examples)}
    objective = spec.objective
    if objective == "dpo":
        from trl import DPOConfig, DPOTrainer

        return DPOTrainer(args=DPOConfig(**common, max_length=settings.max_length, beta=0.1), **kwargs)
    if objective == "orpo":
        from trl.experimental.orpo import ORPOConfig, ORPOTrainer

        config = ORPOConfig(**common, max_length=settings.max_length, beta=0.1)
        return ORPOTrainer(args=config, **kwargs)
    if objective == "kto":
        from trl.experimental.kto import KTOConfig, KTOTrainer

        model.load_adapter(str(checkpoint), adapter_name="reference", is_trainable=False)
        model.set_adapter("default")
        # The reference adapter is fixed, so its log probabilities can be cached.
        precompute_reference = os.environ.get("FINETUNE_KTO_PRECOMPUTE_REFERENCE") == "1"
        config = KTOConfig(**common, max_length=settings.max_length, beta=0.1,
                           precompute_ref_log_probs=precompute_reference)
        return KTOTrainer(args=config, model_adapter_name="default", ref_adapter_name="reference", **kwargs)
    if objective in POLICY_OBJECTIVES:
        from trl import GRPOConfig, GRPOTrainer

        def verified_reward(completions, example_id, **_kwargs):
            # Execute generated SQL against the same database as the gold query.
            return [
                text2sql.reward(text2sql.score(references[item_id], completion[0]["content"], data.root))
                for completion, item_id in zip(completions, example_id, strict=True)
            ]

        policy = {
            "grpo": {"loss_type": "grpo"},
            "dapo": {"loss_type": "dapo", "epsilon_high": 0.28, "mask_truncated_completions": True},
            "gspo": {"loss_type": "grpo", "importance_sampling_level": "sequence",
                     "epsilon": 0.0003, "epsilon_high": 0.0004, "num_iterations": 2},
        }[objective]
        config = GRPOConfig(
            **common, **policy, num_generations=settings.num_generations,
            max_completion_length=settings.rollout_tokens, use_vllm=False, beta=0.0,
            temperature=0.8, remove_unused_columns=False,
        )
        trainer = GRPOTrainer(args=config, reward_funcs=verified_reward, **kwargs)
        # Unsloth switches the tokenizer back to training-mode padding between
        # rollouts. Enforce and verify left padding at the actual generation call.
        tokenizer.padding_side = "left"
        trainer.processing_class.padding_side = "left"
        ensure_left_padded_rollouts(trainer.processing_class)
        return trainer
    from trl import SFTConfig, SFTTrainer

    config = SFTConfig(
        **common, max_length=settings.max_length, packing=False,
        completion_only_loss=objective != "cpt", eos_token=tokenizer.eos_token,
    )
    return SFTTrainer(args=config, **kwargs)


def train(settings: Settings, data: Data, seed: int, name: str, root: Path) -> dict:
    """Load the base or parent model, train the chosen objective, and save its weights."""
    spec = EXPERIMENTS[name]
    if spec.objective == "baseline":
        raise ValueError("Baselines use evaluate directly")
    rows = data.split("train", settings.budget.train_limit, seed=seed)
    parent_dir = root / spec.parent if spec.parent else None
    checkpoint = parent_dir / "model" if parent_dir else None
    parent = read_json(parent_dir / "train.json") if parent_dir else None
    versions = package_versions()
    configuration = {
        "settings": asdict(settings), "seed": seed, "experiment": name, "method": asdict(spec),
        "training_data": data.fingerprint(rows), "source": data.source, "packages": versions,
    }
    if spec.objective == "kto" and os.environ.get("FINETUNE_KTO_PRECOMPUTE_REFERENCE") == "1":
        configuration["precompute_reference_log_probs"] = True
    if spec.objective in POLICY_OBJECTIVES:
        configuration["rollout_padding_side"] = "left"
        configuration["rollout_padding_guard"] = True
    if parent:
        shared = ("settings", "seed", "training_data", "source", "packages")
        if any(parent["configuration"][key] != configuration[key] for key in shared):
            raise ValueError(f"Parent {spec.parent} must use the same data, settings, seed and packages")
        configuration["parent_run"] = parent["signature"]
    signature = digest(configuration)
    destination = root / name
    if destination.exists():
        manifest = read_json(destination / "train.json")
        if manifest["signature"] != signature or not (destination / "model").is_dir():
            raise ValueError(f"The existing run {destination} has different settings or missing weights")
        return manifest
    root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{name}-", dir=root) as temp:
        staging = Path(temp) / "result"
        staging.mkdir()
        model, tokenizer, torch = load(
            settings, spec.weights, seed, training=True, checkpoint=checkpoint,
            logits=spec.objective in PREFERENCE_OBJECTIVES,
        )
        # All supervised, preference and reward methods start from labeled SQL rows.
        examples, references, dropped = build_examples(settings, spec.objective, rows, data, tokenizer, seed)
        batch_size = 2 if spec.objective == "kto" else 1
        common = {
            "output_dir": str(staging / "trainer"), "per_device_train_batch_size": batch_size,
            "gradient_accumulation_steps": settings.gradient_accumulation,
            "num_train_epochs": 1, "max_steps": settings.budget.max_steps,
            "learning_rate": spec.rate, "lr_scheduler_type": "cosine", "warmup_steps": 0,
            "optim": "adamw_8bit", "bf16": True, "seed": seed, "data_seed": seed,
            "report_to": "none", "logging_steps": 1, "save_strategy": "no",
            "gradient_checkpointing": True, "dataloader_num_workers": 0,
        }
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        # This is where TRL computes the objective, backpropagates, and updates weights.
        trainer = trainer_for(settings, spec, model, tokenizer, examples, references, data, common, checkpoint)
        result = trainer.train()
        torch.cuda.synchronize()
        seconds = round(time.perf_counter() - started, 3)
        peak = peak_mib(torch)
        peak_reserved = peak_reserved_mib(torch)
        trainable = sum(param.numel() for param in model.parameters() if param.requires_grad)
        model_dir = staging / "model"
        # Full tuning saves the model; adapter methods save only their learned updates.
        if spec.weights == "full":
            trainer.save_model(str(model_dir))
        else:
            model.set_adapter("default")
            model.peft_config["default"].revision = settings.revision
            model.save_pretrained(str(model_dir), selected_adapters=["default"], safe_serialization=True)
        tokenizer.save_pretrained(str(model_dir))
        manifest = {
            "signature": signature, "configuration": configuration, "train_records": len(examples),
            "selected_questions": len(rows), "filtered": dropped, "optimizer_steps": result.global_step,
            "trainable_parameters": trainable, "train_seconds": seconds, "peak_train_mib": peak,
            "peak_train_reserved_mib": peak_reserved,
            "pipeline_seconds": round(seconds + (parent["pipeline_seconds"] if parent else 0), 3),
            "pipeline_peak_mib": max(peak, parent["pipeline_peak_mib"] if parent else 0),
            "checkpoint_mib": round(sum(path.stat().st_size for path in model_dir.rglob("*") if path.is_file()) / 2**20, 2),
            "gpu": torch.cuda.get_device_name(),
        }
        history = [{key: value if not isinstance(value, float) or math.isfinite(value) else None
                    for key, value in log.items()} for log in trainer.state.log_history]
        write_json(staging / "trainer_history.json", history)
        write_json(staging / "train.json", manifest)
        os.rename(staging, destination)
    return manifest

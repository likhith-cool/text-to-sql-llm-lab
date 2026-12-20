import importlib.util
import os
import platform
import sys
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from .config import Settings

TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def package_versions() -> dict:
    versions = {}
    for name in ("unsloth", "unsloth_zoo", "torch", "transformers", "trl", "peft", "bitsandbytes", "datasets"):
        try:
            versions[name] = version(name)
        except PackageNotFoundError:
            versions[name] = None
    return versions


def runtime() -> tuple:
    if importlib.util.find_spec("unsloth") is None:
        raise RuntimeError("Unsloth is missing. Install the GPU environment from README.md.")
    from unsloth import FastLanguageModel

    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA-enabled PyTorch installation and an NVIDIA GPU are required.")
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("The benchmark profiles require a GPU with BF16 support.")
    memory_limit = os.environ.get("FINETUNE_VRAM_LIMIT_MIB")
    if memory_limit:
        total = torch.cuda.get_device_properties(0).total_memory
        fraction = min(1.0, float(memory_limit) * 2**20 / total)
        if not 0 < fraction <= 1:
            raise ValueError("FINETUNE_VRAM_LIMIT_MIB must be positive")
        torch.cuda.set_per_process_memory_fraction(fraction, device=0)
    return FastLanguageModel, torch


def doctor() -> dict:
    info = {"python": sys.version.split()[0], "executable": sys.executable,
            "platform": platform.platform(), "packages": package_versions()}
    try:
        _, torch = runtime()
        info.update(cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(),
                    total_vram_mib=round(torch.cuda.get_device_properties(0).total_memory / 2**20))
    except Exception as error:
        info["error"] = str(error)
    return info


def load(
    settings: Settings,
    weights: str,
    seed: int,
    *,
    training: bool,
    checkpoint: Path | None = None,
    logits: bool = False,
    context: int | None = None,
) -> tuple:
    """Load pretrained Qwen weights and, when requested, its fine-tuned adapter."""
    # Qwen's Unsloth forward pass reads this setting instead of a loader argument.
    os.environ["UNSLOTH_RETURN_LOGITS"] = "1" if logits else "0"
    fast, torch = runtime()
    from transformers import set_seed

    set_seed(seed)
    full_checkpoint = checkpoint is not None and weights == "full"
    # A baseline loads the pinned pretrained model. Full tuning can reload saved weights.
    model, tokenizer = fast.from_pretrained(
        model_name=str(checkpoint) if full_checkpoint else settings.model,
        revision=None if full_checkpoint else settings.revision,
        load_in_4bit=weights == "4bit",
        load_in_8bit=weights == "8bit",
        load_in_16bit=weights == "bf16" or full_checkpoint,
        full_finetuning=training and weights == "full",
        max_seq_length=context or settings.max_length,
        dtype=torch.bfloat16,
        fast_inference=False,
        use_exact_model_name=True,
        trust_remote_code=False,
        device_map={"": 0},
    )
    # For parameter-efficient tuning, inject LoRA projections and optionally restore them.
    if not full_checkpoint and weights != "full" and (training or checkpoint):
        model = fast.get_peft_model(
            model, r=settings.lora_rank, lora_alpha=2 * settings.lora_rank,
            target_modules=TARGET_MODULES, lora_dropout=0.0, bias="none",
            use_gradient_checkpointing="unsloth", random_state=seed,
        )
        if checkpoint:
            from peft import set_peft_model_state_dict
            from peft.utils import load_peft_weights

            state = load_peft_weights(str(checkpoint), device="cpu")
            incompatible = set_peft_model_state_dict(model, state, adapter_name="default")
            if incompatible.unexpected_keys or any("lora_" in key for key in incompatible.missing_keys):
                raise ValueError(f"Adapter at {checkpoint} does not match the configured base model and LoRA rank")
    if not training:
        fast.for_inference(model)
        model.eval()
    return model, tokenizer, torch


def chat_ids(tokenizer, messages: list[dict], *, generating: bool) -> list[int]:
    return tokenizer.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=generating, return_dict=True
    )["input_ids"]


def peak_mib(torch) -> float:
    return round(torch.cuda.max_memory_allocated() / 2**20, 1)


def peak_reserved_mib(torch) -> float:
    return round(torch.cuda.max_memory_reserved() / 2**20, 1)

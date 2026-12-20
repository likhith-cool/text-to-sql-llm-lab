import tomllib
from dataclasses import dataclass
from pathlib import Path

PROJECTS = ("text2sql",)
PROFILES = ("smoke", "benchmark")


@dataclass(frozen=True)
class Budget:
    train_limit: int
    eval_limit: int
    max_steps: int


@dataclass(frozen=True)
class Settings:
    task: str
    model: str
    max_length: int
    max_new_tokens: int
    rollout_tokens: int
    lora_rank: int
    gradient_accumulation: int
    num_generations: int
    budget: Budget
    revision: str | None = None

    @classmethod
    def load(cls, task: str, profile: str, path: Path | None = None):
        if task not in PROJECTS:
            raise ValueError(f"Unknown project: {task}")
        path = path or Path("projects") / task / "config.toml"
        with path.open("rb") as stream:
            raw = tomllib.load(stream)
        budget = Budget(**raw[profile])
        settings = cls(**{k: v for k, v in raw.items() if k not in PROFILES}, budget=budget)
        if settings.task != task:
            raise ValueError(f"{path} configures {settings.task}, expected {task}")
        if budget.max_steps < -1 or budget.max_steps == 0 or min(budget.train_limit, budget.eval_limit) < 0:
            raise ValueError("Limits must be nonnegative and max_steps must be -1 or positive")
        if not 0 < settings.rollout_tokens <= settings.max_new_tokens < settings.max_length:
            raise ValueError("Require 0 < rollout_tokens <= max_new_tokens < max_length")
        if settings.lora_rank < 1 or settings.num_generations < 2:
            raise ValueError("Require a positive LoRA rank and at least two rollout generations")
        if settings.gradient_accumulation < 1 or settings.gradient_accumulation % settings.num_generations:
            raise ValueError("gradient_accumulation must be a positive multiple of num_generations")
        return settings


@dataclass(frozen=True)
class Experiment:
    objective: str
    weights: str
    rate: float = 0.0
    parent: str | None = None


EXPERIMENTS = {
    "base": Experiment("baseline", "bf16"),
    "base-4bit": Experiment("baseline", "4bit"),
    "base-8bit": Experiment("baseline", "8bit"),
    "sft-qlora": Experiment("sft", "4bit", 2e-4),
    "sft-lora8": Experiment("sft", "8bit", 2e-4),
    "sft-lora": Experiment("sft", "bf16", 2e-4),
    "sft-full": Experiment("sft", "full", 2e-5),
    "cpt-qlora": Experiment("cpt", "4bit", 5e-5),
    "cpt-sft": Experiment("sft", "4bit", 2e-4, "cpt-qlora"),
    "dpo": Experiment("dpo", "4bit", 5e-6, "sft-qlora"),
    "orpo": Experiment("orpo", "4bit", 5e-6, "sft-qlora"),
    "kto": Experiment("kto", "4bit", 1e-6, "sft-qlora"),
    "grpo": Experiment("grpo", "4bit", 5e-6, "sft-qlora"),
    "dapo": Experiment("dapo", "4bit", 5e-6, "sft-qlora"),
    "gspo": Experiment("gspo", "4bit", 5e-6, "sft-qlora"),
}
POLICY_OBJECTIVES = ("grpo", "dapo", "gspo")
CORE = ("base", "base-4bit", "sft-qlora", "sft-lora")


def experiments_for(task: str) -> tuple[str, ...]:
    if task not in PROJECTS:
        raise ValueError(f"Unknown project: {task}")
    return tuple(EXPERIMENTS)


def training_order(names: list[str]) -> list[str]:
    ordered = []
    for name in names:
        parent = EXPERIMENTS[name].parent
        if parent and parent not in ordered:
            ordered.append(parent)
        if name not in ordered:
            ordered.append(name)
    return ordered

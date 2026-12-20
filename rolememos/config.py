"""配置加载：config.json + 环境变量覆盖。"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = ROOT / "config.json"


@dataclass
class ApiConfig:
    api_key: str
    base_url: str = "https://api.deepseek.com"
    model: str = "deepseek-chat"
    temperature: float = 0.6
    max_tokens: int = 700
    timeout: float = 90.0
    max_retries: int = 3


@dataclass
class RuntimeConfig:
    concurrency: int = 3
    token_budget: int = 5000
    output_reserve: int = 450
    max_steps: int = 500


@dataclass
class RuleConfig:
    sheriff_enabled: bool = False
    witch_self_save_first_night: bool = True
    witch_self_save_later: bool = False
    first_night_last_words: bool = True
    later_night_last_words: bool = False
    tie_rerun: bool = True
    allow_explode: bool = True


@dataclass
class MemoryConfig:
    b0_recent: int = 12
    b1_recent: int = 6


@dataclass
class Config:
    api: ApiConfig
    runtime: RuntimeConfig = field(default_factory=RuntimeConfig)
    rules: RuleConfig = field(default_factory=RuleConfig)
    memory: MemoryConfig = field(default_factory=MemoryConfig)
    seed: int = 20261208
    mode: str = "b2"


def load_config(path: Path | str | None = None) -> Config:
    p = Path(path) if path else CONFIG_PATH
    raw = {}
    if p.exists():
        raw = json.loads(p.read_text(encoding="utf-8"))
    api_raw = dict(raw.get("api", {}))
    api_raw["api_key"] = os.environ.get("DEEPSEEK_API_KEY", api_raw.get("api_key", ""))
    api_raw["base_url"] = os.environ.get("DEEPSEEK_BASE_URL", api_raw.get("base_url", "https://api.deepseek.com"))
    api_raw["model"] = os.environ.get("DEEPSEEK_MODEL", api_raw.get("model", "deepseek-chat"))
    api = ApiConfig(**api_raw)
    runtime = RuntimeConfig(**raw.get("runtime", {}))
    rules = RuleConfig(**raw.get("rules", {}))
    memory = MemoryConfig(**raw.get("memory", {}))
    return Config(
        api=api,
        runtime=runtime,
        rules=rules,
        memory=memory,
        seed=raw.get("seed", 20261208),
        mode=raw.get("mode", "b2"),
    )

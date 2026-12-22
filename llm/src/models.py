"""Declarative model config loader, inheritance resolver, and parameter registry."""

import copy
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


DEFAULT_MODELS_CONFIG_PATH = Path(__file__).resolve().parent.parent / "configs" / "models.json"


@dataclass(frozen=True)
class ParamSpec:
    """Single source of truth for a llama-server parameter across server, CLI, and UI."""

    key: str
    flag: str
    value_type: str  # "int", "float", "str", "choice"
    label: str = ""
    placeholder: str = ""
    cli_flags: Tuple[str, ...] = ()
    help_text: str = ""
    choices: Tuple[str, ...] = ()
    ui_group: str = ""  # "core", "model", or "" (hidden in UI by default)
    ui_width: str = "220px"
    summary_fmt: Optional[str] = None
    extra_meta: Dict[str, Any] = field(default_factory=dict)


PARAM_SPECS: Tuple[ParamSpec, ...] = (
    ParamSpec(
        key="ngl",
        flag="-ngl",
        value_type="int",
        cli_flags=("--ngl",),
        help_text="覆盖 GPU 层数 (-ngl)",
    ),
    ParamSpec(
        key="ctx_size",
        flag="-c",
        value_type="int",
        label="上下文 (-c):",
        cli_flags=("--ctx-size", "-c"),
        help_text="覆盖上下文长度 (-c)",
        ui_group="core",
        ui_width="240px",
    ),
    ParamSpec(
        key="flash_attn",
        flag="-fa",
        value_type="str",
        cli_flags=("--flash-attn",),
        help_text="覆盖 Flash Attention (-fa on/off/auto)",
    ),
    ParamSpec(
        key="parallel",
        flag="-np",
        value_type="int",
        cli_flags=("--parallel",),
        help_text="覆盖并发槽位数 (-np)",
    ),
    ParamSpec(
        key="cache_type_k",
        flag="-ctk",
        value_type="str",
        cli_flags=("--cache-type-k",),
        help_text="覆盖 K cache 量化类型 (-ctk)",
    ),
    ParamSpec(
        key="cache_type_v",
        flag="-ctv",
        value_type="str",
        cli_flags=("--cache-type-v",),
        help_text="覆盖 V cache 量化类型 (-ctv)",
    ),
    ParamSpec(
        key="n_cpu_moe",
        flag="--n-cpu-moe",
        value_type="int",
        label="CPU MoE:",
        placeholder="留空不启用",
        cli_flags=("--n-cpu-moe",),
        help_text="覆盖 --n-cpu-moe 参数",
        ui_group="model",
        ui_width="220px",
    ),
    ParamSpec(
        key="temp",
        flag="--temp",
        value_type="float",
        label="温度:",
        placeholder="如 0.7 / 1.0",
        cli_flags=("--temp",),
        help_text="覆盖采样温度 (--temp)",
    ),
    ParamSpec(
        key="top_p",
        flag="--top-p",
        value_type="float",
        label="Top-P:",
        placeholder="如 0.9 / 0.95",
        cli_flags=("--top-p",),
        help_text="覆盖 --top-p 采样参数",
    ),
    ParamSpec(
        key="top_k",
        flag="--top-k",
        value_type="int",
        label="Top-K:",
        placeholder="如 20 / 40",
        cli_flags=("--top-k",),
        help_text="覆盖 --top-k 采样参数",
    ),
    ParamSpec(
        key="min_p",
        flag="--min-p",
        value_type="float",
        label="Min-P:",
        placeholder="如 0.0 / 0.01",
        cli_flags=("--min-p",),
        help_text="覆盖 --min-p 采样阈值（如 0.0 或 0.01）",
    ),
    ParamSpec(
        key="presence_penalty",
        flag="--presence-penalty",
        value_type="float",
        label="重复惩罚:",
        placeholder="如 0.5 / 1.5",
        cli_flags=("--presence-penalty",),
        help_text="覆盖 --presence-penalty 参数（如 0.0~1.5，抑制重复循环）",
        ui_group="model",
        ui_width="220px",
    ),
    ParamSpec(
        key="repeat_penalty",
        flag="--repeat-penalty",
        value_type="float",
        label="Repeat 惩罚:",
        placeholder="如 1.0 / 1.1",
        cli_flags=("--repeat-penalty",),
        help_text="覆盖 --repeat-penalty 参数",
    ),
    ParamSpec(
        key="reasoning",
        flag="--reasoning",
        value_type="choice",
        choices=("auto", "on", "off"),
        cli_flags=("--reasoning",),
        help_text="控制思考开关 (--reasoning on/off/auto)",
    ),
    ParamSpec(
        key="reasoning_budget",
        flag="--reasoning-budget",
        value_type="int",
        label="思考预算:",
        placeholder="如 4096 (-1 不限)",
        cli_flags=("--reasoning-budget",),
        help_text="限制单次思考最大 token 数（如 4096；0 关闭，-1 不限）",
        ui_group="model",
        ui_width="240px",
    ),
    ParamSpec(
        key="reasoning_budget_message",
        flag="--reasoning-budget-message",
        value_type="str",
    ),
)

PARAM_SPEC_MAP: Dict[str, ParamSpec] = {spec.key: spec for spec in PARAM_SPECS}

# Metadata keys in models.json that are NOT llama-server parameters
META_KEYS = frozenset({
    "description",
    "extends",
    "model_url",
    "mmproj_url",
    "draft_url",
    "ui_params",
    "capabilities",
})


def load_models_config(config_path: Optional[Path] = None) -> dict:
    """Load models.json configuration."""
    path = config_path or DEFAULT_MODELS_CONFIG_PATH
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def coerce_param_value(key: str, raw: Any) -> Any:
    """Convert a raw string/scalar value according to PARAM_SPECS, returning None when blank."""
    if raw is None:
        return None
    if isinstance(raw, str):
        text = raw.strip()
        if text == "":
            return None
        spec = PARAM_SPEC_MAP.get(key)
        if spec:
            if spec.value_type == "int":
                return int(text)
            if spec.value_type == "float":
                return float(text)
        return text
    return raw


def parse_kv_overrides(pairs: List[str]) -> Dict[str, Any]:
    """Parse CLI --set key=value pairs into an overrides dict."""
    overrides: Dict[str, Any] = {}
    for item in pairs:
        if "=" not in item:
            raise ValueError(f"--set 参数格式应为 key=value，收到: {item}")
        key, raw_val = item.split("=", 1)
        key = key.strip()
        raw_val = raw_val.strip()
        if raw_val.lower() in ("null", "none"):
            overrides[key] = None
        elif raw_val.lower() == "true":
            overrides[key] = True
        elif raw_val.lower() == "false":
            overrides[key] = False
        elif key == "chat_template_kwargs":
            overrides[key] = json.loads(raw_val)
        elif key == "reasoning_effort":
            overrides.setdefault("chat_template_kwargs", {})
            if isinstance(overrides["chat_template_kwargs"], dict):
                overrides["chat_template_kwargs"]["reasoning_effort"] = raw_val
        elif key in PARAM_SPEC_MAP:
            overrides[key] = coerce_param_value(key, raw_val)
        else:
            # Try JSON literal (number/list/dict), fall back to string
            try:
                overrides[key] = json.loads(raw_val)
            except json.JSONDecodeError:
                overrides[key] = raw_val
    return overrides


def _apply_layer(target: Dict[str, Any], source: Dict[str, Any], skip_none: bool) -> None:
    """Merge a config layer into target with shallow dict merge for nested dicts."""
    for k, v in source.items():
        if k == "extends":
            continue
        if skip_none and v is None:
            continue
        if k in ("chat_template_kwargs", "args") and isinstance(v, dict) and isinstance(target.get(k), dict):
            target[k] = {**target[k], **v}
        else:
            target[k] = copy.deepcopy(v)


def resolve_model_chain(models_cfg: dict, model_name: str) -> List[Dict[str, Any]]:
    """Resolve optional 'extends' inheritance chain from base model to child."""
    models = models_cfg.get("models", {})
    chain: List[Dict[str, Any]] = []
    seen = set()
    cur_name: Optional[str] = model_name

    while cur_name:
        if cur_name in seen:
            raise ValueError(f"models.json 存在循环继承: {cur_name}")
        if cur_name not in models:
            raise ValueError(f"models.json 中找不到继承目标模型: {cur_name}")
        seen.add(cur_name)
        entry = models[cur_name]
        chain.append(entry)
        cur_name = entry.get("extends")

    chain.reverse()
    return chain


def merge_model_params(
    models_cfg: dict,
    model_name: Optional[str],
    overrides: Optional[dict] = None,
) -> dict:
    """Merge defaults, inherited model preset chain, and runtime overrides."""
    merged: Dict[str, Any] = copy.deepcopy(models_cfg.get("defaults", {}))

    if model_name and model_name in models_cfg.get("models", {}):
        for entry in resolve_model_chain(models_cfg, model_name):
            _apply_layer(merged, entry, skip_none=True)

    if overrides:
        _apply_layer(merged, overrides, skip_none=False)

    return merged


def normalize_chat_template_kwargs(params: dict) -> Optional[Any]:
    """Return normalized chat_template_kwargs, resolving --reasoning vs reasoning_effort conflicts."""
    kwargs = params.get("chat_template_kwargs")
    reasoning_mode = str(params.get("reasoning") or "").strip().lower()
    if isinstance(kwargs, dict):
        kwargs = dict(kwargs)
        if reasoning_mode in ("off", "false", "0") and kwargs.get("reasoning_effort") not in (None, "off"):
            kwargs.pop("reasoning_effort", None)
        elif reasoning_mode in ("on", "true", "1") and kwargs.get("reasoning_effort") == "off":
            kwargs.pop("reasoning_effort", None)
    return kwargs


def get_ui_param_keys(model_entry: Optional[dict], params: dict) -> List[str]:
    """Determine which optional model-specific parameter controls to show in the UI.

    Priority:
    1. Explicit ``ui_params`` list on the model entry (or resolved params).
    2. Auto-detect from which model-group params or chat_template_kwargs are configured.
    """
    explicit = params.get("ui_params")
    if isinstance(explicit, list):
        return [str(k) for k in explicit]

    # Custom URL mode: show common tunable controls
    if model_entry is None:
        return ["n_cpu_moe", "reasoning_effort", "reasoning_budget", "presence_penalty"]

    keys: List[str] = []
    # Check chat_template_kwargs / reasoning
    kwargs = params.get("chat_template_kwargs")
    if (isinstance(kwargs, dict) and "reasoning_effort" in kwargs) or params.get("reasoning") is not None:
        keys.append("reasoning_effort")
    if params.get("reasoning_budget") is not None:
        keys.append("reasoning_budget")
    if params.get("presence_penalty") is not None:
        keys.append("presence_penalty")

    extra_args = params.get("extra_args") or []
    args_dict = params.get("args") or {}
    uses_moe = (
        params.get("n_cpu_moe") is not None
        or "-cmoe" in extra_args
        or "--n-cpu-moe" in extra_args
        or "-cmoe" in args_dict
        or "--n-cpu-moe" in args_dict
    )
    if uses_moe:
        keys.append("n_cpu_moe")

    return keys


def format_model_summary(name: str, params: dict) -> str:
    """Format a compact one-line summary for CLI --list output."""
    ctx = params.get("ctx_size", 32768)
    has_mmproj = "是" if params.get("mmproj_url") else "否"
    tags = [f"ctx={ctx}", f"mmproj={has_mmproj}"]
    if params.get("draft_url"):
        tags.append("draft=是")
    if params.get("reasoning") == "off":
        tags.append("thinking=off")
    elif params.get("reasoning_budget") is not None:
        tags.append(f"budget={params['reasoning_budget']}")
    kwargs = params.get("chat_template_kwargs")
    if isinstance(kwargs, dict) and kwargs.get("reasoning_effort"):
        tags.append(f"effort={kwargs['reasoning_effort']}")
    return f"{name} ({', '.join(tags)})"

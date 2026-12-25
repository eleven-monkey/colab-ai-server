"""Declarative SD model config loader, inheritance resolver, and parameter registry."""

import copy
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


DEFAULT_MODELS_CONFIG_PATH = Path(__file__).resolve().parent.parent / "configs" / "models.json"


@dataclass(frozen=True)
class ParamSpec:
    """Single source of truth for an sd-server parameter across server, CLI, and UI."""

    key: str
    flag: str
    value_type: str  # "int", "float", "str", "choice"
    label: str = ""
    placeholder: str = ""
    cli_flags: Tuple[str, ...] = ()
    help_text: str = ""
    choices: Tuple[str, ...] = ()


PARAM_SPECS: Tuple[ParamSpec, ...] = (
    ParamSpec(
        key="steps",
        flag="--steps",
        value_type="int",
        label="默认步数:",
        placeholder="如 8 / 20",
        cli_flags=("--steps",),
        help_text="覆盖服务端默认采样步数 (--steps)",
    ),
    ParamSpec(
        key="cfg_scale",
        flag="--cfg-scale",
        value_type="float",
        label="默认 CFG:",
        placeholder="如 1.0 / 3.0",
        cli_flags=("--cfg-scale",),
        help_text="覆盖服务端默认 CFG Scale (--cfg-scale)",
    ),
    ParamSpec(
        key="sampling_method",
        flag="--sampling-method",
        value_type="str",
        label="采样器:",
        placeholder="如 euler",
        cli_flags=("--sampling-method",),
        help_text="覆盖采样方法 (--sampling-method)",
    ),
    ParamSpec(
        key="sigmas",
        flag="--sigmas",
        value_type="str",
        label="Sigmas 调度:",
        placeholder="逗号分隔，如 1.0,0.97,...,0.0",
        cli_flags=("--sigmas",),
        help_text="覆盖自定义 sigma 调度表 (--sigmas)",
    ),
    ParamSpec(
        key="rng",
        flag="--rng",
        value_type="str",
        label="RNG:",
        placeholder="如 cuda / cpu",
        cli_flags=("--rng",),
        help_text="覆盖随机数生成器 (--rng)",
    ),
    ParamSpec(
        key="backend",
        flag="--backend",
        value_type="str",
        label="后端:",
        placeholder="如 cuda0",
        cli_flags=("--backend",),
        help_text="覆盖计算后端 (--backend)",
    ),
    ParamSpec(
        key="params_backend",
        flag="--params-backend",
        value_type="str",
        label="参数后端:",
        placeholder="如 disk / cpu",
        cli_flags=("--params-backend",),
        help_text="覆盖参数后端 (--params-backend)",
    ),
)

PARAM_SPEC_MAP: Dict[str, ParamSpec] = {spec.key: spec for spec in PARAM_SPECS}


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
        elif key in PARAM_SPEC_MAP:
            overrides[key] = coerce_param_value(key, raw_val)
        else:
            try:
                overrides[key] = json.loads(raw_val)
            except json.JSONDecodeError:
                overrides[key] = raw_val
    return overrides


def _apply_layer(target: Dict[str, Any], source: Dict[str, Any], skip_none: bool) -> None:
    """Merge a config layer into target with shallow dict merge for 'args'."""
    for k, v in source.items():
        if k == "extends":
            continue
        if skip_none and v is None:
            continue
        if k == "args" and isinstance(v, dict) and isinstance(target.get(k), dict):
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


def format_model_summary(name: str, params: dict) -> str:
    """Format a compact one-line summary for CLI --list output."""
    w = params.get("width", 1024)
    h = params.get("height", 1024)
    steps = params.get("steps", 8)
    cfg = params.get("cfg_scale", 1.0)
    tok = "是" if params.get("tokenizer_url") else "否"
    return f"{name} ({w}x{h}, steps={steps}, cfg={cfg}, tokenizer={tok})"

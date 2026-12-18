from __future__ import annotations

import json
from typing import Any, Dict, List, Tuple


TRUE_STRINGS = {"1", "true", "t", "yes", "y", "on"}
FALSE_STRINGS = {"0", "false", "f", "no", "n", "off"}


def parse_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    s = str(value).strip().lower()
    if s in TRUE_STRINGS:
        return True
    if s in FALSE_STRINGS:
        return False
    raise ValueError(f"Expected a boolean value, got {value!r}")


def parse_csv_strings(value: Any) -> List[str]:
    if value is None:
        return []
    if isinstance(value, list):
        return [str(v).strip() for v in value if str(v).strip()]
    s = str(value).strip()
    if not s:
        return []
    if s.startswith("["):
        try:
            raw = json.loads(s)
            if isinstance(raw, list):
                return [str(v).strip() for v in raw if str(v).strip()]
        except Exception:
            pass
    return [part.strip() for part in s.split(",") if part.strip()]


def parse_json_value(value: Any) -> Any:
    if isinstance(value, (dict, list, int, float, bool)) or value is None:
        return value
    s = str(value).strip()
    if not s:
        return {}
    return json.loads(s)


def serialize_parameter_value(value: Any, typ: str) -> str:
    if typ == "bool":
        return "true" if parse_bool(value) else "false"
    if typ == "csv_str":
        return ",".join(parse_csv_strings(value))
    if typ == "json":
        return json.dumps(parse_json_value(value), sort_keys=True, separators=(",", ":"))
    return str(value)


def get_service_limit_for_dwelling(params: Dict[str, Any], dwelling_type: Any) -> float:
    mode = str(params.get("dwelling_service_mode") or "global").strip().lower()
    if mode != "by_dwelling":
        try:
            return float(params.get("max_svc_m", params.get("cov_rad_m", 0.0)) or 0.0)
        except Exception:
            return 0.0

    rules = params.get("dwelling_service_rules")
    if not isinstance(rules, dict):
        try:
            rules = parse_json_value(rules)
        except Exception:
            rules = {}
    key = str(dwelling_type or "").strip().lower()
    if key in rules:
        return float(rules[key])
    if key.startswith("pub") and "public" in rules:
        return float(rules["public"])
    for fallback_key, param_key in (("house", "house_svc_m"), ("business", "business_svc_m"), ("public", "public_svc_m")):
        if key == fallback_key or (fallback_key == "public" and key.startswith("pub")):
            return float(params.get(param_key, 0.0) or 0.0)
    try:
        return float(params.get("max_svc_m", params.get("cov_rad_m", 0.0)) or 0.0)
    except Exception:
        return 0.0


def compile_remote_rule(params: Dict[str, Any]) -> Dict[str, Any]:
    enabled = parse_bool(params.get("remote_rule_enabled", True))
    joiner = str(params.get("remote_rule_join") or "OR").strip().upper()
    if joiner not in {"OR", "AND"}:
        joiner = "OR"
    dist_enabled = parse_bool(params.get("remote_rule_dist_enabled", True))
    poles_enabled = parse_bool(params.get("remote_rule_poles_enabled", True))
    exemptions = {s.lower() for s in parse_csv_strings(params.get("remote_exception_dw_types", []))}
    return {
        "enabled": enabled,
        "join": joiner,
        "distance_enabled": dist_enabled,
        "distance_m": float(params.get("remote_rule_dist_m", params.get("remote_m", 0.0)) or 0.0),
        "poles_enabled": poles_enabled,
        "poles_n": int(params.get("remote_rule_poles_n", params.get("remote_n", 0)) or 0),
        "exceptions": exemptions,
    }


def evaluate_remote_rule(
    *,
    params: Dict[str, Any],
    distance_from_source_m: float | None,
    additional_poles: int | None,
    dwelling_type: Any = None,
) -> Tuple[bool, List[str], Dict[str, Any]]:
    rule = compile_remote_rule(params)
    if not rule["enabled"]:
        return False, [], rule

    dw = str(dwelling_type or "").strip().lower()
    if dw and dw in rule["exceptions"]:
        return False, ["exception_dwelling_type"], rule

    checks: List[bool] = []
    reasons: List[str] = []
    if rule["distance_enabled"]:
        dist = float(distance_from_source_m or 0.0)
        tripped = dist > float(rule["distance_m"])
        checks.append(tripped)
        if tripped:
            reasons.append(f"distance>{rule['distance_m']}")
    if rule["poles_enabled"]:
        poles = int(additional_poles or 0)
        tripped = poles > int(rule["poles_n"])
        checks.append(tripped)
        if tripped:
            reasons.append(f"poles>{rule['poles_n']}")
    if not checks:
        return False, [], rule
    remote = all(checks) if rule["join"] == "AND" else any(checks)
    return remote, reasons, rule


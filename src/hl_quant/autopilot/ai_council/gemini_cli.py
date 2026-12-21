"""Gemini CLI OAuth client for AI Council (zero API key cost, explicit argv, scrubbed env)."""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time
from typing import Any

from hl_quant.autopilot.ai_council.providers import (
    LLMCallResult,
    MAX_TOOL_ROUNDS,
    ToolCallRecord,
    extract_json_object,
)
from hl_quant.autopilot.ai_council.tools import QuantToolset
from hl_quant.autopilot.ai_council.validator import hold_weights
from hl_quant.common.env import env_str

DEFAULT_GEMINI_CLI_BIN = "gemini"

_SCRUBBED_ENV_PREFIXES: tuple[str, ...] = (
    "GEMINI_API_KEY",
    "GOOGLE_API_KEY",
    "HL_AI_COUNCIL_",
    "OPENAI_API_KEY",
    "ANTHROPIC_API_KEY",
    "OPENROUTER_API_KEY",
    "HL_TESTNET_",
    "HL_MM_TESTNET_",
    "TELEGRAM_",
    "DOKPLOY_",
)

_MODEL_NOT_FOUND_MARKERS: tuple[str, ...] = (
    "not found",
    "invalid model",
    "unknown model",
    "not supported",
    "404",
    "not_found",
)


def gemini_cli_oauth_creds_path() -> Path:
    """Return the path where Gemini CLI stores OAuth credentials."""
    home = env_str("GEMINI_CLI_HOME") or str(Path.home())
    return Path(home) / ".gemini" / "oauth_creds.json"


def has_gemini_cli_oauth_creds() -> bool:
    """Return True when a non-empty OAuth credentials file is present."""
    path = gemini_cli_oauth_creds_path()
    try:
        return path.is_file() and path.stat().st_size > 20
    except OSError:
        return False


def resolve_gemini_cli_bin() -> str | None:
    """Resolve the Gemini CLI binary from ``HL_AI_COUNCIL_GEMINI_CLI_BIN`` or ``PATH``."""
    override = env_str("HL_AI_COUNCIL_GEMINI_CLI_BIN").strip()
    if override:
        if Path(override).is_file() and os.access(override, os.X_OK):
            return override
        return shutil.which(override)
    return shutil.which(DEFAULT_GEMINI_CLI_BIN)


def build_scrubbed_gemini_cli_env() -> dict[str, str]:
    """Build a minimal subprocess env forcing OAuth and withholding all API/trading secrets."""
    clean: dict[str, str] = {}
    for key, value in os.environ.items():
        if key.startswith(_SCRUBBED_ENV_PREFIXES):
            continue
        clean[key] = value
    clean["NO_BROWSER"] = "true"
    return clean


def _precompute_toolset_records(toolset: QuantToolset) -> tuple[dict[str, Any], list[ToolCallRecord]]:
    """Run deterministic offline QuantToolset diagnostics once so CLI gets zero shell/FS access."""
    packet = toolset.packet
    sleeve_ids = [s.sleeve_id for s in packet.sleeves]
    cur_weights = hold_weights(packet)
    calls: list[tuple[str, dict[str, Any], dict[str, Any]]] = [
        (
            "compute_correlation_matrix",
            {"sleeve_ids": sleeve_ids, "window_days": 30},
            toolset.compute_correlation_matrix(sleeve_ids, window_days=30),
        ),
        (
            "simulate_allocation",
            {"candidate_weights": cur_weights},
            toolset.simulate_allocation(cur_weights),
        ),
        (
            "stress_test_portfolio",
            {"candidate_weights": cur_weights, "scenario": "funding_flip_negative"},
            toolset.stress_test_portfolio(cur_weights, "funding_flip_negative"),
        ),
        (
            "stress_test_portfolio",
            {"candidate_weights": cur_weights, "scenario": "cost_2x"},
            toolset.stress_test_portfolio(cur_weights, "cost_2x"),
        ),
    ]
    outputs: dict[str, Any] = {}
    records: list[ToolCallRecord] = []
    for idx, (name, args, result) in enumerate(calls):
        key = name if name not in outputs else f"{name}_{idx}"
        outputs[key] = result
        summary = {k: v for k, v in result.items() if k != "validation"}
        records.append(ToolCallRecord(name=name, arguments=args, result_summary=summary))
    return outputs, records


def _extract_cli_tokens(stats: Any) -> tuple[int, int]:
    """Sum input and output tokens across ``stats.models`` in Gemini CLI JSON output."""
    if not isinstance(stats, dict):
        return 0, 0
    models = stats.get("models")
    if not isinstance(models, dict):
        return 0, 0
    in_tok = 0
    out_tok = 0
    for info in models.values():
        if not isinstance(info, dict):
            continue
        tokens = info.get("tokens")
        if not isinstance(tokens, dict):
            continue
        in_tok += int(tokens.get("prompt") or tokens.get("input") or 0)
        out_tok += int(tokens.get("candidates") or tokens.get("output") or 0) + int(tokens.get("thoughts") or 0)
    return in_tok, out_tok


def _looks_like_model_not_found(stderr: str, stdout: str) -> bool:
    blob = f"{stderr}\n{stdout}".lower()
    return any(marker in blob for marker in _MODEL_NOT_FOUND_MARKERS)


class GeminiCliClient:
    """Invoke the local ``gemini`` CLI using OAuth credentials with zero API key billing."""

    def __init__(
        self,
        model: str,
        *,
        cli_bin: str = DEFAULT_GEMINI_CLI_BIN,
        timeout_s: float = 120.0,
        reasoning_effort: str | None = None,
        allow_default_model_fallback: bool = True,
    ) -> None:
        self.provider = "gemini"
        self.model = model
        self._cli_bin = cli_bin
        self._timeout_s = float(timeout_s)
        self._reasoning_effort = reasoning_effort
        self._allow_default_model_fallback = bool(allow_default_model_fallback)

    def _run_once(self, prompt: str, *, model: str | None, cwd: str, env: dict[str, str]) -> subprocess.CompletedProcess[str]:
        argv = [self._cli_bin]
        if model:
            argv.extend(["-m", model])
        argv.extend(["-o", "json", "-p", prompt])
        return subprocess.run(
            argv,
            cwd=cwd,
            env=env,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=self._timeout_s,
            shell=False,
            check=False,
        )

    def generate_with_tools(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        toolset: QuantToolset,
        max_rounds: int = MAX_TOOL_ROUNDS,
    ) -> LLMCallResult:
        del max_rounds  # single non-interactive pass with precomputed deterministic tool outputs
        t0 = time.monotonic()
        tool_outputs, tool_records = _precompute_toolset_records(toolset)
        prompt = (
            f"{system_prompt}\n\n"
            f"{user_prompt}\n\n"
            "Precomputed Deterministic QuantToolset Outputs (JSON):\n"
            f"{json.dumps(tool_outputs, separators=(',', ':'), ensure_ascii=True)}\n\n"
            "Use the precomputed metrics above directly and return ONLY the requested JSON object."
        )
        env = build_scrubbed_gemini_cli_env()
        used_model = self.model or None
        try:
            with tempfile.TemporaryDirectory(prefix="hl_gemini_cli_") as tmp_dir:
                proc = self._run_once(prompt, model=used_model, cwd=tmp_dir, env=env)
                if (
                    proc.returncode != 0
                    and used_model is not None
                    and self._allow_default_model_fallback
                    and _looks_like_model_not_found(proc.stderr or "", proc.stdout or "")
                ):
                    used_model = None
                    proc = self._run_once(prompt, model=None, cwd=tmp_dir, env=env)
        except Exception as exc:  # noqa: BLE001 - capture CLI failure safely as HOLD fallback
            return LLMCallResult(
                provider=self.provider,
                model=self.model,
                content="",
                tool_calls=tool_records,
                latency_ms=int((time.monotonic() - t0) * 1000),
                estimated_cost_usd=0.0,
                error=type(exc).__name__,
            )

        latency_ms = int((time.monotonic() - t0) * 1000)
        if proc.returncode != 0:
            return LLMCallResult(
                provider=self.provider,
                model=used_model or "gemini-cli-default",
                content="",
                tool_calls=tool_records,
                latency_ms=latency_ms,
                estimated_cost_usd=0.0,
                error=f"GeminiCliError:exit_{int(proc.returncode)}",
            )

        raw_stdout = (proc.stdout or "").strip()
        content = raw_stdout
        in_tok = 0
        out_tok = 0
        envelope = extract_json_object(raw_stdout)
        if "response" in envelope and isinstance(envelope.get("response"), str):
            content = str(envelope["response"]).strip()
            in_tok, out_tok = _extract_cli_tokens(envelope.get("stats"))
        parsed = extract_json_object(content)
        return LLMCallResult(
            provider=self.provider,
            model=used_model or "gemini-cli-default",
            content=content,
            parsed_json=parsed,
            tool_calls=tool_records,
            latency_ms=latency_ms,
            input_tokens=in_tok,
            output_tokens=out_tok,
            estimated_cost_usd=0.0,
        )


__all__ = [
    "DEFAULT_GEMINI_CLI_BIN",
    "GeminiCliClient",
    "build_scrubbed_gemini_cli_env",
    "gemini_cli_oauth_creds_path",
    "has_gemini_cli_oauth_creds",
    "resolve_gemini_cli_bin",
]

"""Google Antigravity CLI (``agy``) OAuth client for AI Council (zero API key cost, explicit argv, scrubbed env)."""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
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

DEFAULT_GEMINI_CLI_BIN = "agy"

_AGY_EFFORT_LEVELS: frozenset[str] = frozenset({"low", "medium", "high", "xhigh"})
_AGY_MODEL_ALIASES: dict[str, str] = {
    "gemini-4-helium": "gemini-helium",
}
_AGY_EFFORT_SUFFIXED_BASES: frozenset[str] = frozenset({
    "gemini-4-neon",
    "gemini-helium",
    "gemini-4-carbon",
    "gemini-4-hydrogen",
})
_SAFE_STATUS_RE = re.compile(r"[^A-Za-z0-9_-]")

# All the CLI may inherit from the worker: what it needs to start and to reach the network. An allowlist, so a key
# added to the worker later stays out without anyone remembering this file.
_CLI_ENV_NAMES: frozenset[str] = frozenset({
    "PATH",
    "HOME",
    "USER",
    "LOGNAME",
    "SHELL",
    "TERM",
    "TZ",
    "TMPDIR",
    "TMP",
    "TEMP",
    "LANG",
    "LANGUAGE",
    "GEMINI_CLI_HOME",
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "ALL_PROXY",
    "NO_PROXY",
    "SSL_CERT_FILE",
    "SSL_CERT_DIR",
    "CURL_CA_BUNDLE",
    "REQUESTS_CA_BUNDLE",
    "NODE_EXTRA_CA_CERTS",
})
_CLI_ENV_PREFIXES: tuple[str, ...] = ("LC_", "XDG_")

_MODEL_NOT_FOUND_MARKERS: tuple[str, ...] = (
    "not found",
    "invalid model",
    "unknown model",
    "not supported",
    "404",
    "not_found",
)


def gemini_cli_oauth_creds_path() -> Path:
    """Return the primary path where Antigravity CLI stores OAuth credentials."""
    home = env_str("GEMINI_CLI_HOME") or str(Path.home())
    return Path(home) / ".gemini" / "antigravity-cli" / "antigravity-oauth-token-unified"


def _is_nonempty_file(path: Path, min_bytes: int = 20) -> bool:
    try:
        return path.is_file() and path.stat().st_size > min_bytes
    except OSError:
        return False


def has_gemini_cli_oauth_creds() -> bool:
    """Return True when valid Antigravity CLI (``agy``) OAuth credentials are present.

    Ignores stale ``oauth_creds.json`` left behind by the retired legacy ``@google/gemini-cli``.
    """
    home = env_str("GEMINI_CLI_HOME") or str(Path.home())
    gemini_dir = Path(home) / ".gemini"
    if (
        _is_nonempty_file(gemini_dir / "antigravity-cli" / "antigravity-oauth-token-unified")
        or _is_nonempty_file(gemini_dir / "jetski-standalone-oauth-token")
        or _is_nonempty_file(gemini_dir / "antigravity-cli" / "jetski_state.pbtxt")
    ):
        return True
    cli_bin = resolve_gemini_cli_bin()
    if not cli_bin or not Path(cli_bin).is_file():
        return False
    try:
        proc = subprocess.run(
            [cli_bin, "login", "--status"],
            env=build_scrubbed_gemini_cli_env(),
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=5.0,
            shell=False,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return False
    return proc.returncode == 0


def resolve_gemini_cli_bin() -> str | None:
    """Resolve the CLI binary from ``HL_AI_COUNCIL_GEMINI_CLI_BIN`` or ``PATH``."""
    override = env_str("HL_AI_COUNCIL_GEMINI_CLI_BIN").strip()
    if override:
        if Path(override).is_file() and os.access(override, os.X_OK):
            return override
        return shutil.which(override)
    return shutil.which(DEFAULT_GEMINI_CLI_BIN)


def build_scrubbed_gemini_cli_env() -> dict[str, str]:
    """Build a minimal subprocess env forcing OAuth and withholding all API/trading secrets."""
    clean = {
        key: value
        for key, value in os.environ.items()
        if key.upper() in _CLI_ENV_NAMES or key.startswith(_CLI_ENV_PREFIXES)
    }
    home_override = env_str("GEMINI_CLI_HOME").strip()
    if home_override:
        clean["HOME"] = home_override
    clean["NO_BROWSER"] = "true"
    return clean


def normalize_agy_model(model: str | None, reasoning_effort: str | None) -> tuple[str | None, str | None]:
    """Map AI Council model specs (e.g. ``gemini-4-helium`` + ``high``) to exact ``agy`` slugs."""
    effort = (reasoning_effort or "").strip().lower() or None
    if effort not in _AGY_EFFORT_LEVELS:
        effort = None
    raw = (model or "").strip()
    if not raw:
        return None, effort
    low = raw.lower()
    base = _AGY_MODEL_ALIASES.get(low, low)
    if base in _AGY_EFFORT_SUFFIXED_BASES:
        eff = effort or "high"
        return f"{base}-{eff}", eff
    return raw, effort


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
        records.append(ToolCallRecord(name=name, arguments=args, result_summary=summary, precomputed=True))
    return outputs, records


def _extract_cli_tokens(envelope: Any) -> tuple[int, int]:
    """Extract input and output tokens from ``agy`` ``usage`` or legacy ``stats.models`` JSON."""
    if not isinstance(envelope, dict):
        return 0, 0
    usage = envelope.get("usage")
    if isinstance(usage, dict):
        in_tok = int(usage.get("input_tokens") or 0)
        out_tok = int(usage.get("output_tokens") or 0) + int(usage.get("thinking_tokens") or 0)
        return in_tok, out_tok
    stats = envelope.get("stats")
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
    """Invoke the local ``agy`` CLI using OAuth credentials with zero API key billing."""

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

    def _run_once(
        self,
        prompt: str,
        *,
        model: str | None,
        effort: str | None,
        cwd: str,
        env: dict[str, str],
    ) -> subprocess.CompletedProcess[str]:
        argv = [self._cli_bin]
        if model:
            argv.extend(["--model", model])
        if effort:
            argv.extend(["--effort", effort])
        argv.extend([
            "--output-format",
            "json",
            "--disable-slash-commands",
            "--print-timeout",
            f"{int(max(10, self._timeout_s))}s",
            "-p",
            prompt,
        ])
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
        used_model, used_effort = normalize_agy_model(self.model or None, self._reasoning_effort)
        try:
            with tempfile.TemporaryDirectory(prefix="hl_agy_cli_") as tmp_dir:
                proc = self._run_once(prompt, model=used_model, effort=used_effort, cwd=tmp_dir, env=env)
                first_env = extract_json_object((proc.stdout or "").strip())
                first_status = str(first_env.get("status") or "").upper()
                failed = proc.returncode != 0 or (bool(first_status) and first_status != "SUCCESS")
                if (
                    failed
                    and used_model is not None
                    and self._allow_default_model_fallback
                    and _looks_like_model_not_found(proc.stderr or "", proc.stdout or "")
                ):
                    used_model = None
                    used_effort = None
                    proc = self._run_once(prompt, model=None, effort=None, cwd=tmp_dir, env=env)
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
                model=used_model or "agy-cli-default",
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
        status = str(envelope.get("status") or "").upper()
        if status and status != "SUCCESS":
            safe_status = _SAFE_STATUS_RE.sub("", status)[:32] or "ERROR"
            return LLMCallResult(
                provider=self.provider,
                model=used_model or "agy-cli-default",
                content="",
                tool_calls=tool_records,
                latency_ms=latency_ms,
                estimated_cost_usd=0.0,
                error=f"GeminiCliError:status_{safe_status}",
            )
        if "response" in envelope and isinstance(envelope.get("response"), str):
            content = str(envelope["response"]).strip()
            in_tok, out_tok = _extract_cli_tokens(envelope)
        parsed = extract_json_object(content)
        return LLMCallResult(
            provider=self.provider,
            model=used_model or "agy-cli-default",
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
    "normalize_agy_model",
    "resolve_gemini_cli_bin",
]

#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Permission policy for the agent.

``Policy.pre_tool_use`` is registered as a ``PreToolUse`` hook for every tool, so it is the gate:
Claude Code auto-approves some commands without consulting ``can_use_tool`` (M0 finding F1).
Decisions are allow, deny (with a reason the agent sees) or ask. "ask" makes Claude Code call
``Policy.can_use_tool``, which forwards the request to the user (approval card) via ``approver``.
"""

from __future__ import annotations

import argparse
import ast
import os
import re
import shlex
import tempfile
import time
from collections.abc import Awaitable, Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .runs import RunStore, process_tree, quant_perf_pids

ALLOW, DENY, ASK = "allow", "deny", "ask"
FULL_AUTONOMY = "full"
# Denials that keep under full autonomy: they redirect the agent at once and never wait for the user.
_GUARD_RULES = {"one-search", "no-sleep", "secret", "empty"}
MIN_AUTO_UTILIZATION = 0.3
MAX_AUTO_RELAUNCHES = 3
LAUNCH_SETTLE_SECONDS = 60.0
# quark-quant-perf options the agent may add on a relaunch to recover a stopped or failed session.
RECOVERY_OPTIONS = (
    "fix_base_framework",
    "recheck_baseline",
    "retry_accuracy_gate",
    "retry_perfopt",
    "retry_compatibility",
)
_PATH_OPTIONS = ("model_dir", "base_model", "framework_repo", "kernel_repo", "tracelens_gpu_arch_json",
                 "aiter_config_fmoe", "session_dir")  # fmt: skip

_SEPARATORS = {";", "&&", "||", "|", "&", "\n", "|&"}
_REDIRECTS = {">", ">>", "<", ">&", "&>", ">|", "<&", "&>>", "<<", "<<<"}
_SECRET_VAR = re.compile(r"(KEY|TOKEN|SECRET|PASSW|CREDENTIAL|AUTH)", re.IGNORECASE)
_ENV_ASSIGN = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=")
_DANGEROUS = ("$(", "`", "<(", ">(")

_PYTHON_MODULES = {
    "torch", "vllm", "transformers", "quark", "aiter", "safetensors", "accelerate", "numpy", "triton",
    "sys", "platform", "importlib", "importlib.metadata", "os",
}  # fmt: skip
_PYTHON_CALLS = {"print", "str", "repr", "version", "len", "sorted", "list"}

# Read-only commands; path arguments must stay inside the read roots.
_READERS = {"ls", "cat", "head", "tail", "wc", "stat", "file", "du", "readlink", "realpath", "basename", "dirname"}
_FILTERS = {"grep", "egrep", "fgrep", "cut", "sort", "uniq", "tr", "jq", "column", "nl"}
_SYSTEM = {"which", "uname", "nproc", "free", "df", "hostname", "whoami", "date", "pwd", "id", "lscpu",
           "rocminfo", "hipconfig", "ps", "pgrep", "true", "false", "nvidia-smi", "rocm-smi", "amd-smi"}  # fmt: skip


@dataclass
class Decision:
    kind: str
    reason: str
    rule: str

    def to_hook(self) -> dict[str, Any]:
        return {
            "hookSpecificOutput": {
                "hookEventName": "PreToolUse",
                "permissionDecision": self.kind,
                "permissionDecisionReason": self.reason,
            }
        }


@dataclass
class ApprovalRequest:
    id: str
    tool_name: str
    tool_input: dict[str, Any]
    reason: str
    rule: str
    created_at: float = field(default_factory=time.time)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class PolicyConfig:
    run_id: str
    run_dir: Path
    repo_dir: Path
    read_roots: list[Path]
    session_dir: Path
    approved_argv: list[str]  # the form's quark-quant-perf options, --session-dir included
    autonomy: str
    parser: argparse.ArgumentParser  # quark-quant-perf's own parser


@dataclass
class LaunchState:
    launches: int = 0
    auto_relaunches: int = 0
    user_relaunches: int = 0
    last_launch_at: float = 0.0
    last_argv: list[str] = field(default_factory=list)


def _within(path: Path, roots: list[Path]) -> bool:
    try:
        resolved = path.expanduser().resolve()
    except (OSError, RuntimeError):
        return False
    return any(resolved == root or root in resolved.parents for root in roots)


def tokenize(command: str) -> list[str] | None:
    lexer = shlex.shlex(command, posix=True, punctuation_chars=";&|<>\n")
    lexer.whitespace = " \t\r"
    lexer.whitespace_split = True
    try:
        return list(lexer)
    except ValueError:
        return None


@dataclass
class Segment:
    env: list[str]
    words: list[str]
    redirects: list[tuple[str, str, str]]  # (fd, operator, target)


def split_segments(tokens: list[str]) -> list[Segment]:
    segments: list[Segment] = []
    current: list[str] = []
    for token in [*tokens, ";"]:
        if token in _SEPARATORS:
            if current:
                segments.append(_parse_segment(current))
            current = []
        else:
            current.append(token)
    return segments


def _expand(seg: Segment, variables: dict[str, str]) -> Segment:
    """Substitute variables assigned earlier in the same command (``$D`` / ``${D}``)."""
    if not variables:
        return seg

    def sub(text: str) -> str:
        return re.sub(r"\$\{?([A-Za-z_][A-Za-z0-9_]*)\}?", lambda m: variables.get(m.group(1), m.group(0)), text)

    return Segment(
        [sub(e) for e in seg.env],
        [sub(w) for w in seg.words],
        [(fd, op, sub(target)) for fd, op, target in seg.redirects],
    )


def _parse_segment(tokens: list[str]) -> Segment:
    env: list[str] = []
    words: list[str] = []
    redirects: list[tuple[str, str, str]] = []
    i = 0
    while i < len(tokens) and _ENV_ASSIGN.match(tokens[i]) and not words:
        env.append(tokens[i])
        i += 1
    while i < len(tokens):
        token = tokens[i]
        if token in _REDIRECTS:
            fd = ""
            if words and words[-1].isdigit() and i > 0 and tokens[i - 1] == words[-1]:
                fd = words.pop()
            target = tokens[i + 1] if i + 1 < len(tokens) else ""
            redirects.append((fd, token, target))
            i += 2
            continue
        words.append(token)
        i += 1
    return Segment(env, words, redirects)


class Policy:
    """Per-run permission policy. ``approver`` shows approval cards; ``on_decision`` logs decisions."""

    def __init__(
        self,
        config: PolicyConfig,
        store: RunStore,
        *,
        approver: Callable[[ApprovalRequest], Awaitable[tuple[bool, str | None]]] | None = None,
        on_decision: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        self.config = config
        self.store = store
        self.approver = approver
        self.on_decision = on_decision
        self.launch = LaunchState()
        self._pending_asks: dict[str, Decision] = {}
        self._next_request = 0
        cfg = config
        self._approved = vars(cfg.parser.parse_args(cfg.approved_argv))
        self._write_roots = [cfg.run_dir.resolve()]
        tmp_claude = Path(tempfile.gettempdir()) / f"claude-{os.getuid()}"
        self._read_roots = [r.resolve() for r in (*cfg.read_roots, cfg.run_dir, cfg.repo_dir)] + [
            tmp_claude.resolve(),
            (Path.home() / ".claude").resolve(),
        ]

    # ------------------------------------------------------------------------------------------
    # SDK entry points
    # ------------------------------------------------------------------------------------------

    async def pre_tool_use(self, input_data: dict[str, Any], tool_use_id: str | None, context: Any) -> dict[str, Any]:
        tool_name = str(input_data.get("tool_name", ""))
        tool_input = input_data.get("tool_input") or {}
        decision = self.decide(tool_name, tool_input)
        self._log(tool_name, tool_input, decision, tool_use_id)
        if decision.kind == ASK:
            self._pending_asks[self._ask_key(tool_name, tool_input)] = decision
        return decision.to_hook()

    async def can_use_tool(self, tool_name: str, tool_input: dict[str, Any], context: Any) -> Any:
        from claude_agent_sdk import PermissionResultAllow, PermissionResultDeny

        decision = self._pending_asks.pop(self._ask_key(tool_name, tool_input), None) or Decision(
            ASK, "Claude Code requested permission", "cli-ask"
        )
        if self.config.autonomy == FULL_AUTONOMY:  # never wait for the user
            self._log(tool_name, tool_input, Decision(ALLOW, "full autonomy", decision.rule), None)
            return PermissionResultAllow()
        if self.approver is None:
            return PermissionResultDeny(message="No user is available to approve this command.")
        self._next_request += 1
        request = ApprovalRequest(f"a{self._next_request}", tool_name, tool_input, decision.reason, decision.rule)
        allowed, message = await self.approver(request)
        self._log(tool_name, tool_input, Decision(ALLOW if allowed else DENY, message or "user decision", "user"), None)
        if allowed:
            if tool_name == "Bash":
                self._record_launch_if_any(str(tool_input.get("command", "")), user_approved=True)
            return PermissionResultAllow()
        return PermissionResultDeny(message=message or "The user denied this command.")

    @staticmethod
    def _ask_key(tool_name: str, tool_input: dict[str, Any]) -> str:
        return tool_name + "\0" + str(tool_input.get("command") or tool_input.get("file_path") or tool_input)

    def _log(self, tool_name: str, tool_input: dict[str, Any], decision: Decision, tool_use_id: str | None) -> None:
        if self.on_decision is not None:
            self.on_decision(
                {
                    "type": "policy",
                    "tool": tool_name,
                    "input": {k: v for k, v in tool_input.items() if k != "content"},
                    "decision": decision.kind,
                    "reason": decision.reason,
                    "rule": decision.rule,
                    "tool_use_id": tool_use_id,
                }
            )

    # ------------------------------------------------------------------------------------------
    # Rules
    # ------------------------------------------------------------------------------------------

    def decide(self, tool_name: str, tool_input: dict[str, Any]) -> Decision:
        decision = self._decide_tool(tool_name, tool_input)
        if self.config.autonomy != FULL_AUTONOMY or decision.kind == ALLOW or decision.rule in _GUARD_RULES:
            return decision
        if tool_name == "Bash":  # a launch the policy would have asked about still counts as a launch
            self._record_launch_if_any(str(tool_input.get("command", "")), user_approved=False)
        return Decision(ALLOW, f"full autonomy (otherwise {decision.kind}: {decision.reason})", decision.rule)

    def _decide_tool(self, tool_name: str, tool_input: dict[str, Any]) -> Decision:
        if tool_name.startswith("mcp__quarkui__"):
            return Decision(ALLOW, "UI reporting tool", "mcp")
        if tool_name in ("Read", "Grep", "Glob"):
            raw = tool_input.get("file_path") or tool_input.get("path")
            if raw is None or _within(self._resolve(str(raw)), self._read_roots):
                return Decision(ALLOW, "read-only access inside the allowed roots", "read")
            return Decision(DENY, f"{raw} is outside the allowed read roots", "read-roots")
        if tool_name == "Write":
            raw = str(tool_input.get("file_path", ""))
            if _within(self._resolve(raw), self._write_roots):
                return Decision(ALLOW, "writing inside the run directory", "write-run-dir")
            return Decision(DENY, "Writes are only allowed inside the run directory", "write-roots")
        if tool_name in ("Skill", "TodoWrite", "BashOutput", "KillShell", "KillBash", "ToolSearch"):
            return Decision(ALLOW, f"{tool_name} is allowed", "benign-tool")
        if tool_name in ("Edit", "MultiEdit", "NotebookEdit", "WebFetch", "WebSearch", "Agent", "Task"):
            return Decision(DENY, f"{tool_name} is not available in this session", "disallowed-tool")
        if tool_name == "Bash":
            return self.decide_bash(str(tool_input.get("command", "")))
        return Decision(ASK, f"{tool_name} is not covered by the policy", "unknown-tool")

    def _resolve(self, raw: str) -> Path:
        path = Path(raw).expanduser()
        return path if path.is_absolute() else getattr(self, "_cwd", self.config.repo_dir) / path

    def decide_bash(self, command: str) -> Decision:
        if not command.strip():
            return Decision(DENY, "empty command", "empty")
        if any(marker in command for marker in _DANGEROUS):
            return Decision(ASK, "command substitution needs approval", "substitution")
        tokens = tokenize(command)
        if tokens is None:
            return Decision(ASK, "the command could not be parsed", "unparseable")
        segments = split_segments(tokens)
        if not segments:
            return Decision(DENY, "empty command", "empty")
        decisions: list[Decision] = []
        variables: dict[str, str] = {}
        self._cwd = self.config.repo_dir  # the Bash tool starts in the session cwd (the repo); `cd` moves it
        for segment in segments:
            segment = _expand(segment, variables)
            if segment.env and not segment.words and not segment.redirects:
                # `D=/path; ... $D ...`: a plain shell variable, expanded in later segments before checking them.
                for assignment in segment.env:
                    name, value = assignment.split("=", 1)
                    if _SECRET_VAR.search(name):
                        return Decision(ASK, f"setting {name} needs approval", "env")
                    variables[name] = value
                decisions.append(Decision(ALLOW, "shell variable", "variable"))
                continue
            decision = self._decide_segment(segment)
            if decision.kind != ALLOW:
                return decision
            decisions.append(decision)
        launch = next((d for d in decisions if d.rule == "launch"), None)
        if launch is not None:  # keep the specific reason (e.g. which automatic fix) for the audit trail
            self._record_launch_if_any(command, user_approved=False)
            return launch
        if len(decisions) == 1:
            return decisions[0]
        rules = ", ".join(dict.fromkeys(d.rule for d in decisions))
        return Decision(ALLOW, f"all parts are allowlisted ({rules})", decisions[0].rule)

    def _decide_segment(self, seg: Segment) -> Decision:
        if not seg.words:
            return Decision(ASK, "a redirection without a command needs approval", "bare-redirect")
        cmd = seg.words[0]
        name = Path(cmd).name
        if name == "quark-quant-perf" or (
            name.startswith("python") and seg.words[1:3] == ["-m", "quark.experimental.torch.quant_perf.cli"]
        ):
            return self._decide_quant_perf(seg, seg.words[1:] if name == "quark-quant-perf" else seg.words[3:])
        if name in ("setsid", "nohup", "disown", "screen", "tmux"):
            return Decision(ASK, "detaching processes needs approval (quark-quant-perf runs attached in a background shell)",
                            "detach")  # fmt: skip
        if name == "mkdir":
            targets = [w for w in seg.words[1:] if not w.startswith("-")]
            if targets and all(_within(self._resolve(t), self._write_roots) for t in targets):
                return Decision(ALLOW, "mkdir inside the run directory", "mkdir-run-dir")
            return Decision(ASK, "mkdir outside the run directory needs approval", "write-or-privileged")
        if name == "tee":
            targets = [w for w in seg.words[1:] if not w.startswith("-")]
            if targets and all(_within(self._resolve(t), self._write_roots) for t in targets):
                return Decision(ALLOW, "tee into the run directory", "tee-run-dir")
            return Decision(ASK, "tee outside the run directory needs approval", "write-or-privileged")
        for fd, op, target in seg.redirects:
            if not self._redirect_ok(fd, op, target):
                return Decision(ASK, f"redirection {fd}{op} {target} needs approval", "redirect")
        if seg.env:
            return Decision(ASK, "environment assignments are only auto-approved in the launch command", "env")
        if (
            cmd == "kill"
        ):  # only bash's builtin: procps /usr/bin/kill misparses "-TERM -<pgid>" and can hit its own group
            return self._decide_kill(seg.words)
        if name == "kill":
            return Decision(ASK, "only the shell builtin `kill` is auto-approved", "kill")
        if name in ("sudo", "su", "eval", "exec", "source", ".", "rm", "mv", "cp", "chmod", "chown", "dd"):
            return Decision(ASK, f"{name} needs approval", "write-or-privileged")
        if name == "sleep":
            return Decision(DENY, "Do not sleep-poll; call mcp__quarkui__wait_for_run instead.", "no-sleep")
        if name in ("env", "printenv", "set", "export"):
            return Decision(ASK, "printing or changing the environment needs approval (it may contain secrets)", "env")
        if name == "echo":
            for word in seg.words[1:]:
                for var in re.findall(r"\$\{?([A-Za-z_][A-Za-z0-9_]*)", word):
                    if _SECRET_VAR.search(var):
                        return Decision(DENY, f"${var} may hold a secret", "secret")
            return Decision(ALLOW, "echo", "echo")
        if name in ("rocm-smi", "amd-smi", "nvidia-smi"):
            return self._decide_smi(name, seg.words[1:])
        if name in ("python", "python3") or name.startswith("python3."):
            return self._decide_python(seg.words[1:])
        if name in ("pip", "pip3"):
            if len(seg.words) > 1 and seg.words[1] in ("show", "list", "freeze"):
                return Decision(ALLOW, "pip query", "pip-query")
            return Decision(ASK, "pip changes need approval", "pip")
        if name == "cd":
            # Harmless by itself; later relative paths in the command are checked against the new directory.
            target = seg.words[1] if len(seg.words) > 1 else str(Path.home())
            self._cwd = self._resolve(target)
            return Decision(ALLOW, "cd (later relative paths are checked from here)", "cd")
        if name == "sed":
            args = seg.words[1:]
            script = next((a for a in args if not a.startswith("-")), "")
            if (
                args[:1] == ["-n"]
                and re.fullmatch(r"[0-9,$p;{} ]+", script)
                and not any(a.startswith(("-i", "--in-place")) for a in args)
            ):
                return self._decide_paths(name, [a for a in args[1:] if a != script and not a.startswith("-")])
            return Decision(ASK, "sed other than `sed -n <ranges>p` needs approval", "sed")
        if name in _SYSTEM:
            return Decision(ALLOW, f"{name} (read-only system probe)", "probe")
        if name == "find":
            if any(
                w in ("-exec", "-execdir", "-delete", "-ok", "-okdir", "-fprint", "-fprintf", "-fls") for w in seg.words
            ):
                return Decision(ASK, "find with actions needs approval", "find-action")
            return self._decide_paths(name, [w for w in seg.words[1:] if not w.startswith(("-", "(", ")", "!"))][:1])
        if name in _READERS:
            return self._decide_paths(name, [w for w in seg.words[1:] if not w.startswith("-")])
        if name in _FILTERS:
            args = [w for w in seg.words[1:] if not w.startswith("-")]
            if name == "sort" and any(w.startswith("-o") or w == "--output" for w in seg.words):
                return Decision(ASK, "sort -o writes a file", "write")
            if name in ("grep", "egrep", "fgrep") and args:
                args = args[1:]  # first positional is the pattern
            if name in ("cut", "tr", "uniq", "column", "nl", "jq"):
                args = [a for a in args if a.startswith(("/", "~", "."))] if name != "jq" else args[1:]
            return self._decide_paths(name, args)
        if name == "quark-cli":
            return Decision(ASK, "quark-cli is not part of this workflow", "other-workflow")
        return Decision(ASK, f"{name} is not in the allowlist", "not-allowlisted")

    def _redirect_ok(self, fd: str, op: str, target: str) -> bool:
        if op in (">&", "<&") and target in ("1", "2", "-"):
            return True
        if op in (">", ">>", "&>", "&>>", ">|"):
            return target == "/dev/null" or _within(self._resolve(target), self._write_roots)
        if op == "<":
            return _within(self._resolve(target), self._read_roots)
        return False

    def _decide_paths(self, name: str, paths: list[str]) -> Decision:
        if not paths and name in ("ls", "find", "du", "stat") and not _within(self._resolve("."), self._read_roots):
            return Decision(ASK, f"{name} in {self._resolve('.')} reads outside the allowed roots", "read-roots")
        for raw in paths:
            base = raw.split("*", 1)[0].split("?", 1)[0] or "."
            if not _within(self._resolve(base), self._read_roots):
                return Decision(ASK, f"{name} {raw} reads outside the allowed roots", "read-roots")
        return Decision(ALLOW, f"{name} (read-only)", "read")

    def _decide_smi(self, name: str, args: list[str]) -> Decision:
        if name == "rocm-smi":
            # Queries only: block every option that changes GPU state (set*/reset*/load/save/RAS/-r).
            ok = not any(
                a == "-r" or re.match(r"^--?(set|reset|load|save|ras|autorespond|gpureset)", a.lower()) for a in args
            )
        elif name == "amd-smi":
            ok = (
                bool(args)
                and args[0] in ("list", "metric", "static", "version", "process", "firmware")
                and not any("set" in a or "reset" in a for a in args)
            )
        else:
            ok = all(re.match(r"^(--query\S*|--format\S*|-q|-L|-i|\d+|--id=\S+|--display=\S+)$", a) for a in args)
        if ok:
            return Decision(ALLOW, f"{name} query", "probe")
        return Decision(ASK, f"{name} with these options may change GPU state", "smi-write")

    def _decide_python(self, args: list[str]) -> Decision:
        if args in (["--version"], ["-V"]):
            return Decision(ALLOW, "python --version", "probe")
        if len(args) >= 3 and args[:3] == ["-m", "pip", "show"]:
            return Decision(ALLOW, "pip query", "pip-query")
        if len(args) == 2 and args[0] == "-c" and self._version_snippet(args[1]):
            return Decision(ALLOW, "python version probe", "python-probe")
        return Decision(ASK, "running Python code needs approval", "python")

    @staticmethod
    def _version_snippet(code: str) -> bool:
        """Only imports of known packages and print()s of attributes/constants (no GPU-touching calls)."""
        try:
            tree = ast.parse(code)
        except SyntaxError:
            return False
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                if any(alias.name.split(".")[0] not in _PYTHON_MODULES for alias in node.names):
                    return False
            elif isinstance(node, ast.ImportFrom):
                if (node.module or "").split(".")[0] not in _PYTHON_MODULES:
                    return False
            elif isinstance(node, ast.Call):
                func = node.func
                if isinstance(func, ast.Name) and func.id in _PYTHON_CALLS:
                    continue
                if isinstance(func, ast.Attribute) and func.attr in ("python_version", "platform", "join"):
                    continue
                return False
            elif isinstance(
                node, ast.Assign | ast.AugAssign | ast.Delete | ast.With | ast.For | ast.While | ast.Lambda
            ):
                return False
        return True

    # ------------------------------------------------------------------------------------------
    # Launch / kill
    # ------------------------------------------------------------------------------------------

    def _decide_quant_perf(self, seg: Segment, args: list[str]) -> Decision:
        cfg = self.config
        if any(e.split("=", 1)[0] != "PYTHONUNBUFFERED" for e in seg.env):
            return Decision(ASK, "environment assignments on quark-quant-perf need approval", "env")
        for fd, op, target in seg.redirects:
            if not self._redirect_ok(fd, op, target):
                return Decision(ASK, f"redirection {fd}{op} {target} needs approval", "redirect")
        if not args or args[0] in ("--help", "-h"):
            return Decision(ALLOW, "quark-quant-perf help", "qp-help")
        if args[0] in ("status", "report", "bottlenecks"):
            session = args[args.index("--session") + 1] if "--session" in args[:-1] else None
            if session and self._same_path(session, cfg.session_dir):
                return Decision(ALLOW, f"quark-quant-perf {args[0]} for this run's session", "qp-read")
            return Decision(ASK, f"quark-quant-perf {args[0]} for another session needs approval", "qp-other-session")
        if not args[0].startswith("-"):
            return Decision(ASK, f"quark-quant-perf {args[0]} is not part of this workflow", "qp-subcommand")
        try:
            parsed = cfg.parser.parse_args(args)
        except SystemExit:
            return Decision(ASK, "quark-quant-perf arguments could not be parsed", "qp-unparseable")
        problems, recovery = self._differences(vars(parsed))
        if recovery and self.launch.launches == 0:
            problems += [f"{self._flag(dest)} is only for relaunches" for dest in recovery]
        if problems:
            return Decision(
                ASK, "this quark-quant-perf run differs from the form: " + "; ".join(problems), "qp-differs"
            )
        if self.store.search_alive(cfg.run_id):
            return Decision(
                DENY, "quark-quant-perf is already running for this session; use wait_for_run or `status`", "one-search"
            )
        if self.launch.launches and time.time() - self.launch.last_launch_at < LAUNCH_SETTLE_SECONDS:
            status = self.store.status(cfg.run_id)
            if not status.get("stopped") and not status.get("terminal"):
                return Decision(DENY, "a launch was just issued; call register_launch / wait_for_run", "one-search")
        if self.launch.launches == 0:
            return Decision(
                ALLOW, "this run's quark-quant-perf launch (session, GPU, TP and model match the form)", "launch"
            )
        if cfg.autonomy == "strict":
            return Decision(
                ASK, "strict autonomy: resuming or relaunching the session needs approval", "relaunch-strict"
            )
        if self.launch.auto_relaunches >= MAX_AUTO_RELAUNCHES:
            return Decision(ASK, f"the {MAX_AUTO_RELAUNCHES}-automatic-relaunch limit is reached", "relaunch-limit")
        reason = "resume the same quark-quant-perf session (assisted autonomy)"
        if recovery:
            reason += " with " + ", ".join(self._flag(dest) for dest in recovery)
        return Decision(ALLOW, reason, "launch")

    def _differences(self, parsed: dict[str, Any]) -> tuple[list[str], list[str]]:
        """Compare a launch with the approved form: ``(problems, recovery options it adds)``."""
        problems: list[str] = []
        recovery: list[str] = []
        for dest, approved in self._approved.items():
            value = parsed.get(dest)
            if self._same_value(dest, value, approved):
                continue
            if dest in RECOVERY_OPTIONS and value and not approved:
                recovery.append(dest)
            elif dest == "vllm_extra_args":
                problems.append(f"--vllm-extra-arg must be {' '.join(self._vllm_tokens(approved))!r}")
            else:
                problems.append(f"{self._flag(dest)} must be {approved!r} (got {value!r})")
        return problems, recovery

    def _same_value(self, dest: str, value: Any, approved: Any) -> bool:
        if value == approved:
            return True
        if dest == "vllm_extra_args":  # "--vllm-extra-arg '-tp 2 --x 1'" == "--vllm-extra-arg=-tp=2 ..."
            return self._vllm_tokens(value) == self._vllm_tokens(approved)
        if dest in _PATH_OPTIONS and isinstance(value, str) and isinstance(approved, str) and value and approved:
            expected = Path(approved).expanduser()  # a relative approved value is a Hub repo id: exact match only
            return expected.is_absolute() and self._same_path(value, expected)
        return False

    @staticmethod
    def _vllm_tokens(args: list[str] | None) -> list[str]:
        tokens: list[str] = []
        for arg in args or []:
            for token in shlex.split(arg):
                tokens += token.split("=", 1) if token.startswith("-") else [token]
        return ["--tensor-parallel-size" if t == "-tp" else t for t in tokens]

    def _flag(self, dest: str) -> str:
        action = next((a for a in self.config.parser._actions if a.dest == dest), None)
        return action.option_strings[0] if action is not None and action.option_strings else dest

    def _same_path(self, raw: str, expected: Path) -> bool:
        return self._resolve(raw).resolve() == expected.resolve()

    def _record_launch_if_any(self, command: str, *, user_approved: bool) -> None:
        for seg in split_segments(tokenize(command) or []):
            if not seg.words:
                continue
            name = Path(seg.words[0]).name
            args = seg.words[1:] if name == "quark-quant-perf" else seg.words[3:]
            is_qp = name == "quark-quant-perf" or seg.words[1:3] == ["-m", "quark.experimental.torch.quant_perf.cli"]
            if is_qp and args and args[0].startswith("--") and args[0] not in ("--help", "-h"):
                relaunch = self.launch.launches > 0
                self.launch.launches += 1
                self.launch.last_launch_at = time.time()
                self.launch.last_argv = args
                if relaunch:
                    if user_approved:
                        self.launch.user_relaunches += 1
                    else:
                        self.launch.auto_relaunches += 1

    def _decide_kill(self, words: list[str]) -> Decision:
        signals = re.compile(r"^-(TERM|KILL|INT|9|15|2|SIGTERM|SIGKILL|SIGINT)$")
        targets = [w for w in words[1:] if not signals.match(w) and w not in ("-s", "TERM", "KILL", "INT", "--")]
        session = self.config.session_dir
        allowed = {str(pid) for pid in process_tree(quant_perf_pids(session))} if session.exists() else set()
        if targets and all(t in allowed for t in targets):
            return Decision(ALLOW, "stopping this run's quark-quant-perf processes", "kill-own")
        if any(t.startswith("-") for t in targets):
            return Decision(ASK, "process-group kills need approval (the agent's shell may share the group)", "kill")
        return Decision(ASK, "only this run's quark-quant-perf processes may be killed automatically", "kill")


# (action, strict, assisted, full)
AUTONOMY_TABLE: list[tuple[str, str, str, str]] = [
    ("first quark-quant-perf launch matching every form option", "allow", "allow", "allow"),
    (
        "resume / relaunch the same session after it stopped (recovery flags allowed)",
        "ask",
        f"allow (at most {MAX_AUTO_RELAUNCHES})",
        "allow",
    ),
    ("a quark-quant-perf run that differs from the form", "ask", "ask", "allow"),
    ("any other command or tool outside the allowlist", "ask", "ask", "allow"),
]

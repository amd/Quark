#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Launch the agent-driven quark-quant-perf web UI: ``python -m webui [--port 8090] [--mock]``."""

from __future__ import annotations

import argparse
import logging
import secrets
import sys
from pathlib import Path

from .cli_schema import BindingsLoader
from .schema import DEFAULT_MODELS
from .server import Settings, create_app, default_runs_dir

logger = logging.getLogger("webui")


DEFAULT_MODEL_ROOT = Path("/")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m webui", description="Agent-driven quark-quant-perf web UI.")
    parser.add_argument("--host", default="127.0.0.1", help="Bind address (default: localhost only).")
    parser.add_argument(
        "--port", type=int, default=8090, help="UI port (quark-quant-perf's vLLM server defaults to 8080)."
    )
    parser.add_argument(
        "--model-root",
        action="append",
        type=Path,
        dest="model_roots",
        help="Directory users may browse and use for model/output paths (repeatable). "
        f"Default: {DEFAULT_MODEL_ROOT} (the whole filesystem; the agent may read anywhere under the roots).",
    )
    parser.add_argument("--runs-dir", type=Path, default=default_runs_dir(), help="Where run artifacts are stored.")
    parser.add_argument(
        "--agent-model",
        action="append",
        dest="agent_models",
        help=f"Claude model offered in the form (repeatable; the first is the default). Default: {', '.join(DEFAULT_MODELS)}.",
    )
    parser.add_argument(
        "--mock",
        action="store_true",
        help="Development mode: the agent runs a scripted quark-quant-perf (no GPU work).",
    )
    parser.add_argument("--no-token", action="store_true", help="Disable the access token (not recommended).")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    try:
        import uvicorn
    except ImportError:
        logger.error("FastAPI/uvicorn are required: pip install fastapi uvicorn")
        return 1

    roots = args.model_roots or [DEFAULT_MODEL_ROOT]
    token = None if args.no_token else secrets.token_urlsafe(16)
    loader = BindingsLoader(mock=args.mock).start()  # loads quark-quant-perf's parser (about 0.1 s)
    settings = Settings(
        runs_dir=args.runs_dir,
        model_roots=roots,
        token=token,
        mock=args.mock,
        agent_models=args.agent_models or [],
        ui_port=args.port,
    )
    app = create_app(settings, bindings_loader=loader)

    if args.host not in ("127.0.0.1", "localhost", "::1"):
        logger.warning("Binding to %s exposes the UI beyond this machine; prefer an SSH tunnel.", args.host)
    shown_host = "127.0.0.1" if args.host in ("0.0.0.0", "::") else args.host
    url = f"http://{shown_host}:{args.port}/" + (f"?token={token}" if token else "")
    print(f"\nQuark Quant-Perf UI{' [MOCK MODE]' if args.mock else ''}: {url}", flush=True)
    print(f"Runs directory: {Path(args.runs_dir).expanduser()}", flush=True)
    print(f"Model roots: {', '.join(map(str, roots))}", flush=True)
    print(f"Remote access: ssh -L {args.port}:localhost:{args.port} <this-host>\n", flush=True)
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")
    return 0


if __name__ == "__main__":
    sys.exit(main())

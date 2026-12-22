"""Stdio MCP JSON-RPC 2.0 server backed by panegrid's zero-copy Arrow engine."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from panegrid._native import Engine, generate_fixture_ipc
from panegrid.schemas import SCHEMA_CHRONICLE_TWIN_PATH_V1


def run_stdio_server(engine: Engine) -> None:
    for line in sys.stdin:
        stripped = line.strip()
        if not stripped:
            continue
        resp = engine.handle_mcp(stripped)
        if resp is not None:
            sys.stdout.write(resp + "\n")
            sys.stdout.flush()


def main() -> None:
    parser = argparse.ArgumentParser(description="panegrid bounded <= 4 KiB MCP stdio server")
    parser.add_argument("--input", type=Path, default=None, help="Path to Arrow IPC stream file")
    parser.add_argument(
        "--schema",
        type=str,
        default=SCHEMA_CHRONICLE_TWIN_PATH_V1,
        help="Synthetic schema fixture if --input is omitted",
    )
    parser.add_argument("--rows", type=int, default=65536, help="Fixture row count")
    parser.add_argument("--width", type=int, default=1280, help="Viewport width in pixels")
    parser.add_argument("--height", type=int, default=720, help="Viewport height in pixels")
    args = parser.parse_args()

    if args.input is not None:
        ipc_bytes = args.input.read_bytes()
    else:
        ipc_bytes = generate_fixture_ipc(args.schema, args.rows, 42)
    engine = Engine.from_arrow_ipc(ipc_bytes, width_px=args.width, height_px=args.height)
    run_stdio_server(engine)


if __name__ == "__main__":
    main()

"""Serve one attempt of one job of the general robot interface as Model Context Protocol tools.

python -m ternfield_mcp --task shop_press_start --slot 0
python -m ternfield_mcp --task shop_press_start --slot 0 --transport http --port 8000
python -m ternfield_mcp --task shop_press_start --slot 0 --print-instruction
"""

import argparse
import os
import tempfile
from pathlib import Path

import anyio
import uvicorn
from mcp.server.stdio import stdio_server

from ternfield.seeds import SPLITS
from ternfield.tasks import TASKS

from .attempt import Attempt
from .instruction import instruction
from .server import make_server

HARNESS_DIR = Path("/logs/verifier")
FALLBACK_DIR = Path("mcp-out")


def default_out() -> Path:
    return HARNESS_DIR if HARNESS_DIR.is_dir() and os.access(HARNESS_DIR, os.W_OK) else FALLBACK_DIR


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m ternfield_mcp", description=__doc__.splitlines()[0])
    p.add_argument("--task", required=True, choices=sorted(TASKS))
    p.add_argument("--slot", required=True, type=int, help="the seed slot: which layout of the job")
    p.add_argument("--split", default="public", choices=SPLITS)
    p.add_argument("--master-file", help="file holding the hidden split's master string")
    p.add_argument("--transport", default="stdio", choices=("stdio", "http"))
    p.add_argument("--host", default="127.0.0.1", help="http: the address to listen on")
    p.add_argument("--port", default=8000, type=int, help="http: the port; the tools are served at /mcp")
    p.add_argument(
        "--out", type=Path, help=f"where the records go: {HARNESS_DIR} if it can be written, else ./{FALLBACK_DIR}"
    )
    p.add_argument(
        "--print-instruction", action="store_true", help="print the system text and the job message, and stop"
    )
    return p


async def serve_stdio(server) -> None:
    async with stdio_server() as (read_stream, write_stream):
        await server.run(read_stream, write_stream, server.create_initialization_options())


def main() -> None:
    args = parser().parse_args()
    if args.slot < 0:
        raise SystemExit("--slot must be 0 or more")
    try:
        if args.print_instruction:
            with tempfile.TemporaryDirectory() as unused:  # no record is kept: this is not an attempt
                attempt = Attempt(args.task, args.slot, args.split, args.master_file, Path(unused))
                print(instruction(attempt.session))
                attempt.close()
            return
        attempt = Attempt(args.task, args.slot, args.split, args.master_file, args.out or default_out())
    except ValueError as error:  # the hidden split without its master file
        raise SystemExit(str(error)) from None
    server = make_server(attempt)
    try:
        if args.transport == "stdio":
            anyio.run(serve_stdio, server)
        else:
            uvicorn.run(server.streamable_http_app(host=args.host), host=args.host, port=args.port, log_level="warning")
    finally:
        attempt.close()


if __name__ == "__main__":
    main()

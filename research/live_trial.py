#!/usr/bin/env python3
"""Play one unrated game with the frozen iteration 642 NNUE student."""
import argparse
import getpass
import hashlib
import os
from pathlib import Path
import re
import sys


ROOT = Path(__file__).resolve().parents[1]
BRIDGE = ROOT.parent / "chu-server/target/release/chu-bridge"
ENGINE = ROOT / "chushogi-ab"
MODEL = ROOT / "research/models/az642-signed16.nnue"
MODEL_SHA256 = "1058a93802a24991fc16a980072cddaa5f8c5518713d6caed17ad404d4ad2445"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", default=os.environ.get("CHU_NAME"),
                        help="tournament player name (defaults to CHU_NAME)")
    parser.add_argument("--server", default="panda97.local:4081", metavar="HOST:PORT",
                        help="CSA game endpoint (default: %(default)s)")
    parser.add_argument("--check", action="store_true",
                        help="run the offline USI-Chu conformance check and exit")
    parser.add_argument("--root-guard-nodes", type=int, default=0, metavar="N",
                        help="three-ply defensive proof nodes per candidate (default 0, off)")
    args = parser.parse_args()
    if not 0 <= args.root_guard_nodes <= 1_000_000:
        parser.error("--root-guard-nodes must be between 0 and 1000000")
    for binary in (BRIDGE, ENGINE):
        if not binary.is_file() or not os.access(binary, os.X_OK):
            parser.exit(1, f"Missing executable {binary}. See research/experiments/chu-bridge.md for build commands.\n")
    try:
        digest = hashlib.sha256(MODEL.read_bytes()).hexdigest()
    except OSError as error:
        parser.exit(1, f"Cannot read NNUE model: {error}\n")
    if digest != MODEL_SHA256:
        parser.exit(1, f"{MODEL} differs from the frozen iteration 642 export.\n")

    options = ["--usi-option", f"EvalFile={MODEL}", "--usi-option", "QDepth=2",
               "--usi-option", "Threads=1"]
    if args.root_guard_nodes:
        options.extend(["--usi-option", f"RootGuardNodes={args.root_guard_nodes}"])
    password = os.environ.pop("CHU_PASSWORD", None)
    if args.check:
        os.execv(BRIDGE, [str(BRIDGE), "--conformance", str(ENGINE), *options])
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,32}", args.name or ""):
        parser.error("supply --name or CHU_NAME (1–32 letters, digits, underscores or hyphens)")
    if password is None:
        if not sys.stdin.isatty():
            parser.error("set CHU_PASSWORD when running without a terminal")
        password = getpass.getpass(f"Tournament password for {args.name}: ")
    if not password or any(c.isspace() for c in password):
        parser.error("the CSA login requires a nonempty password without whitespace")
    print(f"Joining the unrated test queue on {args.server} as {args.name} for one game. "
          "Waiting for a second player.", file=sys.stderr, flush=True)
    os.execv(BRIDGE, [str(BRIDGE), "--server", args.server, "--game", "floodgate-600-10F",
                      "--games", "1000", f"--name={args.name}", f"--password={password}",
                      "--engine", str(ENGINE), *options])


if __name__ == "__main__":
    main()

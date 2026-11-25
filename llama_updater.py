"""Backward-compatible command line for the llama.cpp updater.

The updater itself now lives in runners.llama_cpp.LlamaCppUpdater (a class with no
module-level globals, used by LlamaCppRunner). This file only keeps the old CLI
working:

    python llama_updater.py status [--force]   # installed vs latest on GitHub
    python llama_updater.py update [--force]   # download + install the newest build
"""

import json
import os
import sys
import time

from runners.llama_cpp import LlamaCppUpdater

base_dir = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(base_dir, "config.json"), "r") as f:
    CFG = json.load(f)

import logging

logging.basicConfig(level=logging.INFO, format="%(levelname)s - %(message)s")
logger = logging.getLogger("llama_updater")

updater = LlamaCppUpdater(CFG, base_dir, logger)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "status"
    force = "--force" in sys.argv
    if cmd == "status":
        print(json.dumps(updater.check_update(force=force), indent=2, ensure_ascii=False))
    elif cmd == "update":
        updater.update(force=force)
        while True:
            s = updater.get_state()
            sys.stdout.write(f"\r[{s['status']:>10}] {s['progress']:5.1f}%  {s['message'][:90]}")
            sys.stdout.flush()
            if s["status"] in ("done", "error"):
                break
            time.sleep(0.5)
        print()
        print(json.dumps(updater.get_state(), indent=2, ensure_ascii=False))
        sys.exit(0 if updater.get_state()["status"] == "done" else 1)
    else:
        print("Usage: python llama_updater.py [status|update] [--force]")
        sys.exit(1)

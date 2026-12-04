# Copyright 2026 Antonio Pelusi
# SPDX-License-Identifier: Apache-2.0

import os
import signal
import subprocess
import sys
import tempfile
from pathlib import Path

from gui import configs, results, runner


def main():
    text = configs.read_demo_config()
    name = configs.demo_name(text)
    artifacts = results.run_artifacts(name, text)
    env = {**os.environ, "PYTHONWARNINGS": "ignore"}
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(1))
    with tempfile.TemporaryDirectory() as tmp_dir:
        config_path = Path(tmp_dir) / name
        config_path.write_text(text, encoding="utf-8")
        runner.remove_artifacts(artifacts)
        try:
            for script in ("generation.py", "validation.py"):
                code = subprocess.run(
                    [sys.executable, script, str(config_path)],
                    cwd=configs.ROOT,
                    env=env,
                    check=False,
                ).returncode
                if code != 0:
                    return code
        finally:
            runner.remove_artifacts(artifacts)
    return 0


if __name__ == "__main__":
    sys.exit(main())

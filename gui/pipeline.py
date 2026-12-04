# Copyright 2026 Antonio Pelusi
# SPDX-License-Identifier: Apache-2.0

import re

PENDING = "pending"
RUNNING = "running"
DONE = "done"
ERROR = "error"

PHASES = {
    "Generation": [
        "Setup",
        "LoadModel",
        "LoadData",
        "BuildPrompt",
        "SetupFinetuning",
        "Train",
        "Generate",
    ],
    "Validation": [
        "Setup",
        "LoadData",
        "Fidelity",
        "Utility",
        "Privacy",
        "SaveResults",
    ],
}

_PHASE_RE = re.compile(r"^\s*(GENERATION|VALIDATION)\s+\|\s*$")
_RULE_RE = re.compile(r"^-+\|\s*$")
_STAGE_RE = re.compile(r"^=+\|\s*(\w+) (started\.\.\.|completed\.)\s*$")
_BANNER_RE = re.compile(r"^=+\|\s*$")
_HEADING_RE = re.compile(r"^=+\|\s*(\S.*?)\.*\s*$")
_TEXT_RE = re.compile(r"^  .{16}: ")


def is_text(line):
    return bool(_TEXT_RE.match(line))


def log_line(line, in_banner):
    if _BANNER_RE.match(line):
        return None, None, not in_banner
    if in_banner:
        match = _PHASE_RE.match(line)
        if match:
            return "phase", match.group(1), True
        return None, None, True
    if _RULE_RE.match(line):
        return "rule", None, False
    match = _STAGE_RE.match(line)
    if match:
        if match.group(2) == "completed.":
            return None, None, False
        return "heading", match.group(1), False
    match = _HEADING_RE.match(line)
    if match:
        return "heading", match.group(1), False
    if not is_text(line):
        return None, None, False
    return "text", line, False


def label(name):
    return re.sub(r"(?<=[a-z])(?=[A-Z])", " ", name)


class PipelineTracker:
    def __init__(self):
        self.order = [(p, s) for p, stages in PHASES.items() for s in stages]
        self.reset()

    def reset(self):
        self.status = {key: PENDING for key in self.order}
        self.phase = None
        self.current = None

    def feed(self, line):
        match = _PHASE_RE.match(line)
        if match:
            self.phase = match.group(1).capitalize()
            return []
        match = _STAGE_RE.match(line)
        if not match:
            return []
        key = (self.phase, match.group(1))
        if key not in self.status:
            return []
        if match.group(2) == "completed.":
            self.status[key] = DONE
            self.current = None
        else:
            self.status[key] = RUNNING
            self.current = key
        return [key]

    def finish(self, returncode):
        if returncode == 0:
            return []
        key = self.current
        if key is None:
            key = next((k for k in self.order if self.status[k] == PENDING), None)
        if key is None:
            return []
        self.status[key] = ERROR
        self.current = None
        return [key]

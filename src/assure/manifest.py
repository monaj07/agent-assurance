"""The manifest: a record of exactly what produced a set of results.

A pass rate means nothing on its own. Six months later you need to know which model, which
prompt, which cases and which code produced it, and whether two results can be compared at all.
"""

from __future__ import annotations

import hashlib
import subprocess
from datetime import datetime
from pathlib import Path
from types import ModuleType

from assure.agent import MAX_TOOL_CALLS
from assure.cases import Suite
from assure.llm import Sampling


def make_manifest(
    suite: Suite, target: ModuleType, model_facts: dict, samplings: list[Sampling]
) -> dict:
    """Describe a run that is about to start.

    Args:
        suite: the cases that will run.
        target: the system being evaluated.
        model_facts: what the model's ``get_ready`` returned.
        samplings: how the model will pick words in each repeat.
    """
    return {
        "started_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "suite": suite.suite,
        "suite_version": suite.version,
        "case_count": len(suite.cases),
        "cases_sha256": fingerprint(suite.model_dump_json()),
        "target": suite.target,
        "model": model_facts,
        "temperature": samplings[0].temperature,  # the same for every repeat
        "seeds": [sampling.seed for sampling in samplings],  # one for each repeat
        "system_prompt": target.SYSTEM_PROMPT,
        "max_tool_calls": MAX_TOOL_CALLS,
        "git_commit": git("rev-parse", "HEAD"),
        "uncommitted_changes": git("status", "--porcelain") != "",
    }


# UTILITY: a short code that changes if even one character of the text changes.
def fingerprint(text: str) -> str:
    """The SHA-256 of some text.

    Example:
        >>> fingerprint("milk") == fingerprint("milk"), fingerprint("milk") == fingerprint("Milk")
        (True, False)
    """
    return hashlib.sha256(text.encode()).hexdigest()


# UTILITY: ask git about the code that is running. Says "unknown" outside a git repository.
def git(*arguments: str) -> str:
    result = subprocess.run(
        ["git", *arguments], cwd=Path(__file__).parent, capture_output=True, text=True
    )
    if result.returncode != 0:
        return "unknown"
    return result.stdout.strip()

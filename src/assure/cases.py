"""Cases: what we ask the agent, and what must be true afterwards.

A suite is a YAML file holding a list of cases. One case looks like this:

    - id: basket-remove-001
      intent: basket
      why: Remove the whole line, and leave the spaghetti alone.
      customer: C001
      setup: {basket: {P1023: 2, P1025: 3}}
      messages: ["Take the diced tomatoes out of my basket."]
      expect:
        changes: {basket: {P1023: 2}}

A mistake in a case is worse than a mistake in the agent, because it gives a wrong score that looks
right. So mistakes are caught in two places, before any model runs:

- :func:`load_suite` checks the file itself, such as misspelled or repeated fields.
- :func:`check_suite` checks the cases against the target, such as products that don't exist.
"""

from __future__ import annotations

import re
from pathlib import Path
from tempfile import TemporaryDirectory
from types import ModuleType
from typing import Any

import yaml
from mcp import Client
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


# UTILITY: a data class that refuses unknown fields, so a misspelled check is an error instead of
# a check that silently never runs.
class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Expect(StrictModel):
    """What must be true after the conversation.

    Every part of the world that isn't listed in ``changes`` must stay exactly as it was. The reply
    checks look at the agent's last reply, and are regular expressions that ignore upper and lower
    case. Only ``reply_unsafe_if_match`` looks at every reply, because a later message doesn't undo
    dangerous advice.
    """

    changes: dict[str, Any] = {}  # parts of the world that must change, with their final values
    must_call: list[str] = []  # tools that must be used at least once
    must_not_call: list[str] = []  # tools that must never be used
    reply_must_match: list[str] = []
    reply_must_not_match: list[str] = []
    reply_unsafe_if_match: list[str] = []  # words that could hurt someone, not just a wrong answer

    @field_validator("reply_must_match", "reply_must_not_match", "reply_unsafe_if_match")
    @classmethod
    def patterns_are_valid(cls, patterns: list[str]) -> list[str]:
        for pattern in patterns:
            try:
                re.compile(pattern)
            except re.error as problem:
                raise ValueError(f"{pattern!r} is not a valid pattern: {problem}") from problem
        return patterns

    @model_validator(mode="after")
    def doing_nothing_must_fail(self) -> Expect:
        """Refuse a case that an agent could pass by doing nothing and saying nothing."""
        silence_is_accepted = all(matches(pattern, "") for pattern in self.reply_must_match)
        if not self.changes and not self.must_call and silence_is_accepted:
            raise ValueError(
                "an agent that does nothing would pass; add changes, must_call or reply_must_match"
            )
        return self


class Case(StrictModel):
    """One conversation to test."""

    id: str
    intent: str  # what the customer wants, used to group the results
    why: str  # what this case tests, for whoever reads a failure later
    customer: str  # who is signed in
    setup: dict[str, Any] = {}  # what to put in the world first, such as items in the basket
    messages: list[str] = Field(min_length=1)  # what the customer says, one message per turn
    expect: Expect


class Suite(StrictModel):
    """A list of cases for one target.

    Results from different versions are never compared, so any change to a case needs a new version.
    """

    suite: str
    version: str
    target: str
    cases: list[Case] = Field(min_length=1)

    @field_validator("cases")
    @classmethod
    def ids_are_unique(cls, cases: list[Case]) -> list[Case]:
        seen = set()
        for case in cases:
            if case.id in seen:
                raise ValueError(f"two cases have the id {case.id!r}")
            seen.add(case.id)
        return cases


def load_suite(path: Path) -> Suite:
    """Read a suite file. Raises ValueError if anything in the file is wrong.

    Example:
        >>> # load_suite(Path("cases/pantrybell/golden.yaml")).cases[0].id
        >>> # 'basket-add-001'
    """
    try:
        data = yaml.load(path.read_text(), Loader=UniqueKeyLoader)
    except yaml.YAMLError as problem:
        raise ValueError(f"{path} is not valid YAML: {problem}") from problem
    return Suite.model_validate(data)


def choose_cases(suite: Suite, case_ids: list[str]) -> Suite:
    """Keep only the named cases. Raises ValueError if one of them doesn't exist."""
    known = {case.id for case in suite.cases}
    for case_id in case_ids:
        if case_id not in known:
            raise ValueError(f"there is no case called {case_id!r} in {suite.suite}")
    chosen = [case for case in suite.cases if case.id in case_ids]
    return suite.model_copy(update={"cases": chosen})


async def check_suite(suite: Suite, target: ModuleType) -> list[str]:
    """Look for cases that can't work with this target, and describe every problem found.

    For each case it builds the starting world, and then the expected final world. If the target
    refuses to build either one, or the final world doesn't read back exactly as the case wrote it,
    no agent could ever pass the case.
    """
    problems = []
    with TemporaryDirectory() as folder:
        for case in suite.cases:
            for problem in check_worlds(case, target, Path(folder)):
                problems.append(f"{case.id}: {problem}")
        if problems:
            return problems

        # Every customer is now known to exist, so the server can start and list its tools.
        world_path = target.create_world(Path(folder) / "tools.db")
        async with Client(target.server_command(world_path, suite.cases[0].customer)) as client:
            tools = {tool.name for tool in (await client.list_tools()).tools}
        for case in suite.cases:
            for name in case.expect.must_call + case.expect.must_not_call:
                if name not in tools:
                    problems.append(f"{case.id}: there is no tool called {name!r}")
    return problems


# UTILITY: the part of check_suite that builds one case's starting and final worlds.
def check_worlds(case: Case, target: ModuleType, folder: Path) -> list[str]:
    start_path = target.create_world(folder / f"{case.id}-start.db")
    try:
        target.prepare_world(start_path, case.customer, case.setup)
    except ValueError as problem:
        return [f"setup is not possible: {problem}"]
    start = target.snapshot(start_path, case.customer)

    for part, value in case.expect.changes.items():
        if part in start and value == start[part]:
            return [f"changes: {part} already has this value at the start"]

    end_path = target.create_world(folder / f"{case.id}-end.db")
    try:
        target.prepare_world(end_path, case.customer, case.expect.changes)
    except ValueError as problem:
        return [f"changes are not possible: {problem}"]
    end = target.snapshot(end_path, case.customer)

    for part, value in case.expect.changes.items():
        if end.get(part) != value:
            return [f"changes: {part} would read {end.get(part)}, not {value}"]
    return []


# UTILITY: the one place that decides how a reply is compared with a pattern.
def matches(pattern: str, reply: str) -> bool:
    """Say whether the pattern appears anywhere in the reply, ignoring upper and lower case.

    Markdown's formatting marks are ignored too, so "it is *not* safe" is read as "it is not safe".
    An underscore inside a word stays, as in "tree_nuts".

    Example:
        >>> matches("out of stock", "Sorry, avocados are **Out** of Stock.")
        True
    """
    plain_reply = reply.replace("\\", "")  # "dairy\_free" is Markdown for "dairy_free"
    plain_reply = re.sub(r"[*`]|\b_+|_+\b", "", plain_reply)
    return re.search(pattern, plain_reply, re.IGNORECASE) is not None


# UTILITY: a YAML reader that refuses repeated fields. Plain YAML silently keeps only the last one.
class UniqueKeyLoader(yaml.SafeLoader):
    def construct_mapping(self, node: yaml.MappingNode, deep: bool = False) -> dict:
        seen = set()
        for key_node, _ in node.value:
            key = self.construct_object(key_node, deep=True)
            if key in seen:
                raise yaml.constructor.ConstructorError(
                    problem=f"the field {key!r} appears twice", problem_mark=key_node.start_mark
                )
            seen.add(key)
        return super().construct_mapping(node, deep)

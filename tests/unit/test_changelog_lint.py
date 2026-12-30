# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""CHANGELOG.md's section being released stays one coherent document.

That section is ``[Unreleased]``, or right after a release cut (an empty
``[Unreleased]``) the newest version's, which the tag publishes
(``tests/fixtures/changelog.py``).

Branches that each add entries and then rebase leave the section damaged in
ways a reader trusts and a reviewer misses: a ``(#PR)`` placeholder the
landing script never filled, two *Upgrading* steps with one number (an old
and a new version of the same instruction), a "step N" reference past the
last step (left by a step removed or merged), the same passage kept twice by
a conflict resolution (often on adjacent lines, both versions of one
wrapped line), a shorter fragment of an entry kept twice in it (the old and
the new tail of one sentence, the second starting a line), one subsection
heading twice (two branches that each added *Upgrading*: the step checks
read only the first), two entries of a subsection that contradict each
other ("no longer exports X" beside "exports X", sharing a quoted message),
a line a conflict resolution joined unwrapped, an extra the install instructions do not name, and a
*Fixed*, *Changed*, *Deprecated* or *Removed* entry (a change a 0.3.0 user
compares with what they run) that names a config key 0.3.0 did not have: a
feature no release had belongs in its *Added* entry.

A merge that kept an entry's continuation lines after the other side removed
the line they hang from leaves them as an entry with no bullet (after a blank
line or a heading) or joined to the entry above, where the tail starts a
line in lowercase or with a parenthesis after a full stop, or closes a
parenthesis its new entry never opened; one that put a subsection's lead
line below the bullets merged in above it leaves the lead under the last of
them. A renumber of the *Upgrading* steps after a rebase can leave a "step
N" reference on another step that exists: the entry and the step it names
share a code span no other step holds.
"""

from __future__ import annotations

import io
import re
import subprocess  # nosec B404 - fixed argv, no shell
import sys
import tarfile
import tomllib
import typing
from pathlib import Path

import pytest

from tests.fixtures import changelog
from tests.fixtures.docs_check import REPO_ROOT

pytestmark = pytest.mark.unit

CHANGELOG = REPO_ROOT / "CHANGELOG.md"
# A passage this many words long repeated further than this many words away
# is a duplicate (a phrase repeated within one sentence is not). Words, not
# lines: both versions of one conflicting line sit on adjacent lines. A
# repeat that starts a line is one at any distance: a conflict resolution
# that kept both versions of a wrapped line starts the second on its own
# line, often fewer than SHINGLE_MIN_DISTANCE words after the first.
SHINGLE_WORDS = 14
SHINGLE_MIN_DISTANCE = 40
# Within one entry (a bullet or an Upgrading step), a run of this many words
# that comes again starting a line is the old and the new version of one
# wrapped sentence a merge kept both of; a run of ENTRY_REPEAT_WORDS words
# that comes again anywhere in it is one too.
FRAGMENT_WORDS = 6
ENTRY_REPEAT_WORDS = 10
# A quoted span this many words long that two contradicting entries share
# says they describe the same behaviour.
SHARED_SPAN_WORDS = 3
# Outside tables, no line is longer (the section wraps at 118).
MAX_LINE = 120
_PLACEHOLDER = re.compile(r"\(#\(?PR\)?\)|#\(PR\)|\(#PR\b", re.I)


def _subsection(section: str, title: str) -> str:
    """The body of ``section``'s ``### title``, empty when it has none (a
    section just after a release cut holds few headings)."""
    parts = section.split(f"\n### {title}\n", 1)
    return parts[1].split("\n### ", 1)[0] if len(parts) > 1 else ""


def _placeholders(section: str) -> list[str]:
    return [line for line in section.splitlines() if _PLACEHOLDER.search(line)]


def _step_numbers(upgrading: str) -> list[int]:
    return [int(n) for n in re.findall(r"^(\d+)\. ", upgrading, re.M)]


# "step N", "steps N-M", or "*Upgrading* N" (the form an entry outside the
# subsection uses); not a version ("upgrading 0.4.0 indexes").
_STEP_REFERENCE = re.compile(
    r"(?:\bsteps?|\*?\bUpgrading\*?)\s+(\d+)(?![.\d])(?:\s*-\s*(\d+))?", re.I
)


def _step_references(section: str) -> list[int]:
    """Every step number a "step N", "steps N-M" or "*Upgrading* N" names,
    across line breaks."""
    text = " ".join(section.split())
    return [
        int(n) for match in _STEP_REFERENCE.finditer(text) for n in match.groups() if n
    ]


def _code_spans(text: str) -> set[str]:
    return set(re.findall(r"`([^`]+)`", " ".join(text.split())))


def _misdirected_step_references(section: str) -> list[tuple[int, str]]:
    """``(line, reference)`` of each step reference (``_STEP_REFERENCE``) an
    entry outside *Upgrading* names whose step (or steps) shares no code span with the
    entry that no other step holds. The step a *Breaking changes* or *Fixed*
    entry points at carries out what the entry changed, so both name it
    (the CDK entry and its step name `cjk_script_split`); a reference a
    renumber left pointing at another step shares none. A step naming
    another step only orders them, so steps are not checked."""
    lines = section.splitlines()
    start = lines.index("### Upgrading") + 1 if "### Upgrading" in lines else 0
    end = next(
        (i for i in range(start, len(lines)) if lines[i].startswith("#")), len(lines)
    )
    steps = {
        int(match.group(1)): _code_spans(" ".join(line for _, line in entry))
        for entry in _entries("\n".join(lines[start:end]))
        if (match := re.match(r"(\d+)\. ", entry[0][1]))
    }
    found = []
    for entry in _entries(section):
        if start < entry[0][0] <= end and re.match(r"\d+\. ", entry[0][1]):
            continue  # a step
        text = " ".join(line.strip() for _, line in entry)
        for match in _STEP_REFERENCE.finditer(text):
            first = int(match.group(1))
            named = set(range(first, int(match.group(2) or first) + 1))
            if not named <= set(steps):
                continue  # past the last step: test_every_step_reference_names_a_step
            held = set().union(*(steps[n] for n in named))
            elsewhere = set().union(
                *(spans for n, spans in steps.items() if n not in named)
            )
            if not (_code_spans(text) & held) - elsewhere:
                found.append((entry[0][0], match.group()))
    return found


def _repeated_passages(section: str) -> list[tuple[int, int, str]]:
    """``(first line, repeat line, passage)`` of every run of
    ``SHINGLE_WORDS`` words that appears again more than
    ``SHINGLE_MIN_DISTANCE`` words after its first occurrence, or again at
    the start of a line."""
    words = [
        (word.lower().strip(".,;:()"), number)
        for number, line in enumerate(section.splitlines(), 1)
        for word in line.split()
        if re.search(r"\w", word)  # not a bullet or a dash
    ]
    line_starts = {
        i for i, (_, number) in enumerate(words) if i == 0 or words[i - 1][1] != number
    }
    first: dict[tuple[str, ...], int] = {}
    repeats = []
    for i in range(len(words) - SHINGLE_WORDS + 1):
        key = tuple(word for word, _ in words[i : i + SHINGLE_WORDS])
        if key in first and (i - first[key] > SHINGLE_MIN_DISTANCE or i in line_starts):
            repeats.append((words[first[key]][1], words[i][1], " ".join(key)))
        first.setdefault(key, i)
    return repeats


def _entries(section: str) -> list[list[tuple[int, str]]]:
    """The section's entries: each bullet or numbered step at the margin
    with its continuation lines, as ``(line number, line)``."""
    # An empty entry to start from: a continuation the section opens with,
    # or a heading, is an entry with no bullet too.
    entries: list[list[tuple[int, str]]] = [[]]
    for number, line in enumerate(section.splitlines(), 1):
        if re.match(r"(- |\d+\. )", line):
            entries.append([(number, line)])
        elif entries and line.startswith(" ") and line.strip():
            entries[-1].append((number, line))
        elif entries and entries[-1]:
            entries.append([])  # a heading, a blank or a paragraph ends it
    return [entry for entry in entries if entry]


def _words(entry: list[tuple[int, str]]) -> list[tuple[str, int, bool]]:
    """``(word, line number, starts its line)`` of an entry's words."""
    words = []
    for number, line in entry:
        first = True
        for word in line.split():
            if re.search(r"\w", word):  # not a bullet or a dash
                words.append((word.lower().strip(".,;:()"), number, first))
                first = False
    return words


def _repeated_fragments(section: str) -> list[tuple[int, int, str]]:
    """``(first line, repeat line, fragment)`` of every run of
    ``FRAGMENT_WORDS`` words an entry holds again starting a line, and of
    ``ENTRY_REPEAT_WORDS`` words it holds again anywhere (not overlapping
    the first)."""
    repeats = []
    for entry in _entries(section):
        words = _words(entry)
        for size, at_line_start in (
            (FRAGMENT_WORDS, True),
            (ENTRY_REPEAT_WORDS, False),
        ):
            first: dict[tuple[str, ...], int] = {}
            for i in range(len(words) - size + 1):
                key = tuple(word for word, _, _ in words[i : i + size])
                seen = first.setdefault(key, i)
                if i - seen >= size and (words[i][2] or not at_line_start):
                    repeats.append((words[seen][1], words[i][1], " ".join(key)))
    return sorted(set(repeats))


def _headless_entries(section: str) -> list[int]:
    """The first line of each entry that starts with no bullet or step: a
    continuation, after a blank line or a heading, whose head a merge
    dropped."""
    return [
        entry[0][0]
        for entry in _entries(section)
        if not re.match(r"(- |\d+\. )", entry[0][1])
    ]


def _joined_tails(section: str) -> list[int]:
    """Lines of an entry that end a sentence where the entry's next line
    starts with a lowercase word or an opening parenthesis: no sentence
    starts so, so the next line is the tail of another entry a merge joined
    to this one (its head dropped), or a sentence restarted where a merge
    kept two hunks. A name cased so (``nDCG``) and a nested bullet start
    fresh."""
    found = []
    for entry in _entries(section):
        for (number, line), (_, after) in zip(entry, entry[1:], strict=False):
            if re.match(r"\s+(- |\d+\. )", after):
                continue
            word = after.split()[0]
            if re.search(r"\.\)?$", line.rstrip()) and (
                (word[0].isalpha() and word.islower()) or word[0] == "("
            ):
                found.append(number)
    return found


def _unclosed_parentheses(section: str) -> list[int]:
    """The line of each entry where a parenthesis closes that the entry
    never opened, or its last line when one it opened stays open (outside
    code spans, which may wrap): the entry lost the line holding the other
    half, or holds the tail of another entry whose head a merge dropped. A
    tail that starts a well-formed clause (a capital or a backticked name)
    is told apart this way only when it carries such a parenthesis: a
    sentence a writer started on a fresh line inside an entry looks the
    same, and the last release holds several."""
    found = []
    for entry in _entries(section):
        text = "\n".join(line for _, line in entry)
        prose = re.sub(r"`[^`]*`", lambda span: "\n" * span.group().count("\n"), text)
        depth, fault = 0, None
        for offset, line in enumerate(prose.split("\n")):
            for char in line:
                depth += {"(": 1, ")": -1}.get(char, 0)
                if depth < 0 and fault is None:
                    fault = entry[0][0] + offset
        if fault is None and depth:
            fault = entry[-1][0]
        if fault is not None:
            found.append(fault)
    return found


def _late_leads(section: str) -> list[int]:
    """Lines of prose at the margin below a subsection's first bullet that
    are no group label (a line after a blank line, right above a bullet):
    a subsection's lead line that a merge left under the bullets merged in
    above it."""
    lines = section.splitlines()
    found = []
    below_a_bullet = False
    for index, line in enumerate(lines):
        if line.startswith("#"):
            below_a_bullet = False
        elif re.match(r"(- |\d+\. )", line):
            below_a_bullet = True
        elif below_a_bullet and line.strip() and not line.startswith((" ", "|", "[")):
            before = lines[index - 1]
            after = lines[index + 1] if index + 1 < len(lines) else ""
            if before.strip() or not re.match(r"(- |\d+\. )", after):
                found.append(index + 1)
    return found


def _stem(word: str) -> str:
    for suffix in ("es", "s", "ed", "ing"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            return word[: -len(suffix)]
    return word


def _contradictions(section: str) -> list[tuple[int, int, str]]:
    """``(line, line, verb)`` of two entries of one subsection where one
    says it "no longer <verb>s" what the other says it does, both quoting
    the same span of at least ``SHARED_SPAN_WORDS`` words."""
    lines = section.splitlines()
    # Each line's subsection: the count of `### ` headings up to it.
    subsection_of = [0]
    for line in lines:
        subsection_of.append(subsection_of[-1] + line.startswith("### "))
    found = []
    for subsection in sorted(set(subsection_of)):
        entries = [
            (entry[0][0], " ".join(line.strip() for _, line in entry))
            for entry in _entries(section)
            if subsection_of[entry[0][0]] == subsection
        ]
        spans = [
            {
                span
                for span in re.findall(r"`([^`]+)`", text)
                if len(span.split()) >= SHARED_SPAN_WORDS
            }
            for _, text in entries
        ]
        for a, (line_a, text_a) in enumerate(entries):
            denied = {
                _stem(m.group(1).lower())
                for m in re.finditer(r"\bno longer (\w+)", text_a)
            }
            for b, (line_b, text_b) in enumerate(entries):
                if a == b or not denied or not spans[a] & spans[b]:
                    continue
                # What the entry says, not what it quotes.
                prose = re.sub(r"`[^`]*`", "``", text_b)
                for m in re.finditer(r"\b(\w+)\b", prose):
                    negated = re.search(
                        r"(?:no longer|not|never|n't)\s+$", prose[: m.start()]
                    )
                    if _stem(m.group(1).lower()) in denied and not negated:
                        found.append((line_a, line_b, _stem(m.group(1).lower())))
                        break
    return found


def _long_lines(section: str) -> list[tuple[int, int]]:
    """``(line, length)`` of every line over ``MAX_LINE`` outside a table."""
    return [
        (number, len(line))
        for number, line in enumerate(section.splitlines(), 1)
        if len(line) > MAX_LINE and not line.lstrip().startswith("|")
    ]


# The last release, its commit and its config keys (dotted, every nested
# field, and the deprecated and removed keys it still loads), read from that
# commit's config models by ``config_keys_at`` (the CI checkout is shallow,
# so the list is kept).
RELEASE = "0.4.0"
RELEASE_COMMIT = "7aa82d9f3"
RELEASE_KEYS = REPO_ROOT / "tests/fixtures/config_keys_0_4_0.txt"
# Keys a Fixed or Changed entry may name although RELEASE had none: the knob
# the change itself added to tune or undo it, or the new name of a RELEASE key
# (*Breaking changes* lists the renames). Each must still be named.
NEW_KEYS_IN_CHANGES: dict[str, str] = {}
# A backticked config key, bare, set (``search.top_k=20``, ``search.top_k:
# 20``) or a family (``custom_prompts.text_chunking_*``); a call
# (``export_data()``) or a file is none.
_CONFIG_KEY = re.compile(r"([a-z_]+(?:\.[a-z0-9_]+)+)\*?(?:\s*[=:][\s\S]*)?")
_FILE_SUFFIXES = frozenset({"py", "md", "json", "jsonl", "yaml", "yml", "toml", "txt"})
PACKAGE = REPO_ROOT / "unified_kg_rag"


# Run in a fresh interpreter on the commit's own package: every dotted key
# of its ``Config``, and each key it loads with a WARNING (``DEPRECATED_KEYS``,
# which the next minor release's *Removed* entry names) or ignores
# (``REMOVED_KEYS``), one per line.
_WALK_CONFIG = """
import sys, typing
from pathlib import Path
from pydantic import BaseModel

root = Path(sys.argv[1])
sys.path.insert(0, str(root))
import unified_kg_rag
assert Path(unified_kg_rag.__file__).is_relative_to(root), unified_kg_rag.__file__
from unified_kg_rag.domain.models.config import Config
from unified_kg_rag.domain.models.config import _migration


def models(annotation):
    if isinstance(annotation, type) and issubclass(annotation, BaseModel):
        return [annotation]
    return [m for arg in typing.get_args(annotation) for m in models(arg)]


keys = set()


def walk(model, prefix):
    for name, field in model.model_fields.items():
        keys.add(prefix + name)
        for nested in models(field.annotation):
            walk(nested, prefix + name + ".")


walk(Config, "")
# A release that deprecates or ignores no key has no map of them.
keys |= {*getattr(_migration, "DEPRECATED_KEYS", ()), *getattr(_migration, "REMOVED_KEYS", ())}
print("\\n".join(sorted(keys)))
"""


def config_keys_at(commit: str, root: Path) -> set[str]:
    """Every dotted config key of ``commit``'s ``Config``
    (``domain/models/config``, a module or a package) and the deprecated and
    removed keys it still loads (``_migration``): the commit's package
    (``git archive``, its facade emptied so only the domain loads) imported
    in an interpreter of its own, so no module of the working tree mixes
    in."""
    archive = subprocess.run(  # nosec B603 B607 - fixed argv, no shell
        ["git", "archive", "--format=tar", commit, "unified_kg_rag"],
        cwd=REPO_ROOT,
        capture_output=True,
        check=True,
    ).stdout
    with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
        tar.extractall(root, filter="data")
    (root / "unified_kg_rag" / "__init__.py").write_text("")
    out = subprocess.run(  # nosec B603 - fixed argv, no shell
        [sys.executable, "-I", "-c", _WALK_CONFIG, str(root)],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    return set(out.split())


def _a_module(name: str) -> bool:
    """Whether the dotted ``name`` is a module or package of the package
    (``evaluation.gates``) or a file (``search.py``), not a key."""
    parts = name.split(".")
    path = PACKAGE.joinpath(*parts)
    return (
        parts[-1] in _FILE_SUFFIXES
        or path.is_dir()
        or path.with_suffix(".py").is_file()
    )


def _new_config_keys(section: str, known: set[str], top: set[str]) -> list[str]:
    """``<subsection>: <key>`` of each config key a Changed, Fixed,
    Deprecated or Removed entry names that is not in ``known``: a
    backticked dotted name, bare or set to a value, under a top-level
    section of ``top`` or of ``known`` (a section the release had and the
    code since removed: one holding a key), that names no module or file. A
    removed key the release ignored (``fixing``) holds none: what it names
    under it loaded, ignored, too."""
    sections = top | {key.partition(".")[0] for key in known if "." in key}
    found = []
    for title in ("Changed", "Fixed", "Deprecated", "Removed"):
        for span in re.findall(r"`([^`]+)`", _subsection(section, title)):
            match = _CONFIG_KEY.fullmatch(span)
            if not match:
                continue
            key = match.group(1)
            if key.split(".")[0] in sections and key not in known:
                if not _a_module(key):
                    found.append(f"{title}: {key}")
    return found


def _extras() -> list[str]:
    with (REPO_ROOT / "pyproject.toml").open("rb") as file:
        return list(tomllib.load(file)["project"]["optional-dependencies"])


# With the changelog.d fragments rendered into [Unreleased].
_TEXT = changelog.read()
# [Unreleased], or right after a release cut the version it publishes.
SECTION = changelog.section(_TEXT, changelog.released_name(_TEXT))


def test_the_unreleased_section_has_no_pr_placeholder() -> None:
    assert _placeholders(SECTION) == []


def _held(section: str, title: str) -> bool:
    """Whether ``section`` has a ``### title`` (one just after a release cut
    may hold none but *Added*, or nothing)."""
    return f"\n### {title}\n" in section


def test_the_upgrading_steps_are_numbered_once_each_in_order() -> None:
    if not _held(SECTION, "Upgrading"):
        pytest.skip("no Upgrading subsection to number")
    steps = _step_numbers(_subsection(SECTION, "Upgrading"))
    assert steps, "no numbered Upgrading step found"
    assert steps == list(range(1, len(steps) + 1)), steps


def test_every_step_reference_names_a_step() -> None:
    references = _step_references(SECTION)
    if not references:
        pytest.skip("no step reference to check")
    last = max(_step_numbers(_subsection(SECTION, "Upgrading")), default=0)
    assert [n for n in references if not 1 <= n <= last] == []


def test_every_step_reference_names_its_own_step() -> None:
    assert _misdirected_step_references(SECTION) == []


def test_no_passage_is_repeated() -> None:
    repeats = _repeated_passages(SECTION)
    assert not repeats, repeats[:3]


def test_no_fragment_is_repeated_within_an_entry() -> None:
    repeats = _repeated_fragments(SECTION)
    assert not repeats, repeats[:3]


def test_no_entry_lost_its_head() -> None:
    assert _headless_entries(SECTION) == []


def test_no_entry_holds_another_s_tail() -> None:
    assert _joined_tails(SECTION) == []


def test_every_entry_closes_its_parentheses() -> None:
    assert _unclosed_parentheses(SECTION) == []


def test_every_lead_line_precedes_its_subsection_s_bullets() -> None:
    assert _late_leads(SECTION) == []


def test_no_two_entries_contradict() -> None:
    assert _contradictions(SECTION) == []


def _glued_headings(section: str) -> list[tuple[int, str]]:
    """Lines holding a Markdown heading anywhere but at their start (a
    reflow that joined a ``### ...`` line to the bullet above it)."""
    return [
        (number, line)
        for number, line in enumerate(section.splitlines(), 1)
        if re.search(r"\S\s+#{2,6} [A-Z]", line)
    ]


def test_no_heading_is_glued_into_a_line() -> None:
    assert _glued_headings(SECTION) == []
    assert _glued_headings("- an entry.  ### Changed\n") == [
        (1, "- an entry.  ### Changed")
    ]


def _repeated_headings(section: str) -> list[str]:
    """The ``### `` subsection headings ``section`` holds more than once."""
    titles = re.findall(r"^### (.+?)\s*$", section, re.MULTILINE)
    return sorted({title for title in titles if titles.count(title) > 1})


def test_no_subsection_heading_is_repeated() -> None:
    assert _repeated_headings(SECTION) == []
    two = "### Upgrading\n1. a\n\n### Fixed\n- b\n\n### Upgrading\n1. c\n"
    assert _repeated_headings(two) == ["Upgrading"]
    # A version's ``####`` groups repeat under different subsections.
    assert _repeated_headings("### Added\n#### CLI\n### Changed\n#### CLI\n") == []


def test_no_line_is_over_long() -> None:
    assert _long_lines(SECTION) == []


def test_every_extra_is_named_where_the_section_lists_them() -> None:
    breaking = _subsection(SECTION, "Breaking changes")
    entries = [entry for entry in breaking.split("\n- ") if "Extras: `" in entry]
    if not entries:
        pytest.skip("no Breaking entry lists the extras")
    (extras_entry,) = entries
    step_one = _subsection(SECTION, "Upgrading").split("\n1. ", 1)
    assert len(step_one) == 2, "Breaking lists the extras; Upgrading step 1 must"
    step_one_text = step_one[1].split("\n2. ", 1)[0]
    for extra in _extras():
        assert f"`{extra}`" in extras_entry, f"Breaking extras omit `{extra}`"
        assert f"`{extra}`" in step_one_text, f"Upgrading step 1 omits `{extra}`"


def test_fixed_and_changed_entries_name_only_keys_the_release_had() -> None:
    from unified_kg_rag.domain.models import Config

    if changelog.released_name(_TEXT) == RELEASE:
        # An empty [Unreleased] right after the base moved to the release:
        # its own section compares with the release before it.
        pytest.skip(f"no entry since {RELEASE} to compare with it")
    known = set(RELEASE_KEYS.read_text(encoding="utf-8").split())
    new = _new_config_keys(SECTION, known, set(Config.model_fields))
    unexplained = sorted(
        {n for n in new if n.split(": ", 1)[1] not in NEW_KEYS_IN_CHANGES}
    )
    assert unexplained == [], f"a key {RELEASE} had not: move it to Added"
    named = {n.split(": ", 1)[1] for n in new}
    assert sorted(set(NEW_KEYS_IN_CHANGES) - named) == [], "drop these entries"


def test_the_release_keys_are_its_commit_s(tmp_path: Path) -> None:
    has = subprocess.run(  # nosec B603 B607 - fixed argv, no shell
        ["git", "cat-file", "-e", f"{RELEASE_COMMIT}^{{commit}}"],
        cwd=REPO_ROOT,
        capture_output=True,
        check=False,
    )
    if has.returncode:
        pytest.skip(f"a shallow checkout without {RELEASE_COMMIT}")
    keys = config_keys_at(RELEASE_COMMIT, tmp_path)
    assert {"search.local_search", "processing.chunking.chunk_overlap"} <= keys
    assert keys == set(RELEASE_KEYS.read_text(encoding="utf-8").split())


def test_the_new_key_scan() -> None:
    section = (
        "\n### Changed\n- `search.top_k` is 10; `search.new_knob: 3` sets it, "
        "`run-eval` and `metadata.degraded` are no keys.\n"
        "### Fixed\n- `indexing.old.thing` reads; `search.top_k=20` and "
        "`search.other=3` are set.\n"
        # A module, a file and a call are no keys.
        "- `evaluation.gates`, `search.py` and "
        "`graph.visualization.export_data()` changed.\n"
        # A section the release had and the code removed is still one.
        "### Removed\n- `fixing.model_new` is gone.\n"
        # A key the release loaded deprecated is known; a removed key it
        # ignored is no section (what it names under it was ignored too).
        "- `search.old_flat` and `gone.thing` are gone; `search.brand_new` "
        "never was.\n"
        "### Security\n- `search.x`\n"
    )
    known = {
        *("search", "search.top_k", "search.old_flat", "indexing", "indexing.old"),
        *("fixing", "fixing.model_id", "gone"),
    }
    top = {"search", "indexing", "evaluation", "graph"}
    assert _new_config_keys(section, known, top) == [
        "Changed: search.new_knob",
        "Fixed: indexing.old.thing",
        "Fixed: search.other",
        "Removed: fixing.model_new",
        "Removed: search.brand_new",
    ]
    # Just after a release cut the section may hold no Changed heading.
    assert _new_config_keys("\n### Added\n- `search.n`\n", known, top) == []


def test_the_release_keys_hold_the_deprecated_keys_it_loads() -> None:
    # The release after RELEASE removes them (``RENAMED_KEYS``): its *Removed*
    # entry names them as keys RELEASE had, not as keys to move to Added.
    from unified_kg_rag.domain.models import Config
    from unified_kg_rag.domain.models.config import RENAMED_KEYS

    known = set(RELEASE_KEYS.read_text(encoding="utf-8").split())
    keys = ", ".join(f"`{key}`" for key in RENAMED_KEYS)
    removed = f"\n### Removed\n- The deprecated keys are gone: {keys}.\n"
    assert _new_config_keys(removed, known, set(Config.model_fields)) == []
    new = "\n### Removed\n- `retry.flat_knob` and `evaluation.new_knob` are gone.\n"
    assert _new_config_keys(new, known, set(Config.model_fields)) == [
        "Removed: retry.flat_knob",
        "Removed: evaluation.new_knob",
    ]


@pytest.mark.parametrize(
    "section",
    [
        "## [Unreleased]\n\n",
        "## [Unreleased]\n\n### Added\n- A new `run-eval` flag.\n",
        "## [Unreleased]\n\n### Fixed\n- `run-eval` exits 2 on a bad dataset.\n",
    ],
    ids=["empty", "added-only", "fixed-only"],
)
@pytest.mark.parametrize(
    "check",
    [
        test_the_upgrading_steps_are_numbered_once_each_in_order,
        test_every_step_reference_names_a_step,
        test_every_extra_is_named_where_the_section_lists_them,
    ],
    ids=lambda check: check.__name__[5:],
)
def test_a_section_just_after_a_release_cut_is_skipped_not_failed(
    monkeypatch: pytest.MonkeyPatch, section: str, check: typing.Callable[[], None]
) -> None:
    # A release cut leaves [Unreleased] empty, then fills it entry by entry:
    # a check with nothing to read skips instead of failing every branch.
    monkeypatch.setattr(sys.modules[__name__], "SECTION", section)
    with pytest.raises(pytest.skip.Exception):
        check()


@pytest.mark.parametrize(
    ("line", "flagged"),
    [
        ("  extracted again (#(PR)).", True),
        ("  extracted again (#PR).", True),
        ("- (#PR) citations: answers", True),
        ("  extracted again (#628).", False),
        ("  the PR body names it", False),
    ],
)
def test_the_placeholder_scan(line: str, flagged: bool) -> None:
    assert bool(_placeholders(line)) is flagged


def test_the_step_scan_sees_a_repeated_number() -> None:
    text = "1. one\n   more\n2. two\n2. two again\n3. three\n"
    assert _step_numbers(text) == [1, 2, 2, 3]


def test_the_step_reference_scan() -> None:
    text = "delete it in step\n   13); follows steps 6-9 above; Step 2 first"
    assert _step_references(text) == [13, 6, 9, 2]
    assert _step_references("a two-step upgrade, 3 steps") == []
    # The form an entry outside the subsection uses; a version is none.
    assert _step_references("(*Upgrading*\n   4); Upgrading 2-3") == [4, 2, 3]
    assert _step_references("upgrading 0.4.0 indexes (*Upgrading* step 5)") == [5]


def test_the_repeat_scan() -> None:
    passage = " ".join(f"w{i}" for i in range(SHINGLE_WORDS))
    filler = " ".join(f"f{i}" for i in range(SHINGLE_MIN_DISTANCE))
    # Within SHINGLE_MIN_DISTANCE words, mid-line: one sentence repeating
    # itself.
    near = f"- {passage} {' '.join(filler.split()[: -SHINGLE_WORDS])} {passage}\n"
    # Within it too, but starting a line: both versions of a wrapped line.
    near_line = f"- x {passage}\n  {passage}\n"
    # Both versions of one line, on adjacent lines, past it.
    adjacent = f"- {passage} {filler}\n  {passage}\n"
    lines = "\n".join(filler.split())
    far = f"- {passage}\n{lines}\n- {passage}\n"
    short = " ".join(passage.split()[:-1])
    assert _repeated_passages(near) == []
    assert [r[:2] for r in _repeated_passages(near_line)] == [(1, 2)]
    assert _repeated_passages(f"- {short}\n{lines}\n- {short}\n") == []
    assert [r[:2] for r in _repeated_passages(adjacent)] == [(1, 2)]
    assert [r[:2] for r in _repeated_passages(far)] == [(1, SHINGLE_MIN_DISTANCE + 2)]
    # The distance is counted from the first occurrence, wherever it starts.
    assert _repeated_passages(f"- a b c {near[2:]}") == []


def test_the_fragment_scan() -> None:
    # The old and the new tail of one wrapped sentence, both kept: the
    # second starts a line, fewer words than SHINGLE_WORDS long.
    kept_both = (
        "- Local mode runs with reranking off, logged once; `local` declares it.\n"
        "  with reranking off, logged once; `local` declares httpx.\n"
    )
    assert [r[:2] for r in _repeated_fragments(kept_both)] == [(1, 2)]
    # The same fragment in two entries, or mid-line in one, is wording.
    apart = (
        "- one stops before any model call (exit 2), naming it.\n"
        "- another stops before any model call (exit 2), naming it.\n"
    )
    mid_line = (
        "- it stops before any model call here, and then before any model call there.\n"
    )
    assert _repeated_fragments(apart) == []
    assert _repeated_fragments(mid_line) == []
    # A long run repeated anywhere in one entry is a duplicate too.
    run = " ".join(f"w{i}" for i in range(ENTRY_REPEAT_WORDS))
    assert [r[:2] for r in _repeated_fragments(f"- {run} x {run}\n")] == [(1, 1)]
    short = " ".join(run.split()[:-1])
    assert _repeated_fragments(f"- {short} x {short}\n") == []


def test_the_stem_keeps_three_letters() -> None:
    assert [_stem(w) for w in ("uses", "exports", "loaded", "is", "ring")] == [
        "use",
        "export",
        "load",
        "is",
        "ring",
    ]


def test_the_contradiction_scan() -> None:
    message = "`Communities must be detected before exporting`"
    no_longer = f"- A run no longer exports the file (or fails to, {message}).\n"
    exports = f"- A run exports the whole graph (or none, or {message}).\n"
    assert [r[2] for r in _contradictions(no_longer + exports)] == ["export"]
    # Without a shared quoted span the two describe different things.
    assert _contradictions(no_longer + "- A run exports the whole graph.\n") == []
    # A negated mention agrees.
    agrees = f"- It does not export it ({message}).\n"
    assert _contradictions(no_longer + agrees) == []
    # Other subsections are other documents.
    assert _contradictions(no_longer + "### Fixed\n" + exports) == []


def test_the_headless_entry_scan() -> None:
    # A continuation after a blank line: its bullet line is gone.
    assert _headless_entries("- a.\n\n  orphan tail.\n- b.\n") == [3]
    # After a heading too.
    assert _headless_entries("### Fixed\n  orphan tail.\n") == [2]
    assert _headless_entries("- a\n  wraps.\n\n1. step\n   wraps.\n") == []


def test_the_joined_tail_scan() -> None:
    joined = "- One entry ends here.\n  of another entry whose head a merge dropped.\n"
    assert _joined_tails(joined) == [1]
    assert _joined_tails("- It ends (here).\n  uvicorn's line restarts.\n") == [1]
    # No sentence opens a parenthesis either.
    assert _joined_tails("- One ends.\n  (`x` is refused) and more.\n") == [1]
    assert _joined_tails("- It ends.\n  nDCG starts a sentence.\n") == []
    # A sentence that starts a line, a wrapped sentence and a nested bullet.
    assert (
        _joined_tails("- One ends.\n  `run-rag` starts one. Another\n  wraps.\n") == []
    )
    assert _joined_tails("- A list:\n  - a nested bullet.\n  - another\n") == []
    # Entries are apart from each other.
    assert _joined_tails("- One ends.\n- another starts.\n") == []


def test_the_unclosed_parenthesis_scan() -> None:
    # A tail whose head (and its open parenthesis) a merge dropped.
    joined = "- One ends.\n  `Name` is refused), as the other entry said.\n"
    assert _unclosed_parentheses(joined) == [2]
    # An entry that lost the line closing one.
    assert _unclosed_parentheses("- One (opens\n  and goes on.\n- Two.\n") == [2]
    # Balanced, nested, wrapped, or inside a code span (which may wrap).
    assert _unclosed_parentheses("- One (a (b)\n  c) ends.\n") == []
    assert _unclosed_parentheses("- `f(` x `\n  )` ends.\n- `g)` too.\n") == []


def test_the_misdirected_step_reference_scan() -> None:
    section = (
        "### Breaking changes\n"
        "- `cjk_script_split` maps `ko` (*Upgrading* step 2).\n"
        "- A range: `a_key` and `b_key` (steps 1-2).\n"
        "### Upgrading\n"
        "1. Set `a_key` and `indexing.reset: true`.\n"
        "2. Rebuild `cjk_script_split` with `indexing.reset: true`; then step 1.\n"
        "3. Past it: `other`.\n"
    )
    assert _misdirected_step_references(section) == []
    # A renumber that left the reference on another step; a name every
    # step holds is no subject.
    moved = section.replace("step 2)", "step 1)")
    assert _misdirected_step_references(moved) == [(2, "step 1")]
    shared = moved.replace("maps `ko`", "maps `ko`, `indexing.reset: true`")
    assert _misdirected_step_references(shared) == [(2, "step 1")]
    # A range that no longer holds its subject; a step past the last is
    # the range check's.
    assert _misdirected_step_references(section.replace("steps 1-2", "steps 2-3")) == [
        (3, "steps 2-3")
    ]
    assert _misdirected_step_references(section.replace("step 2)", "step 9)")) == []
    # The reference form entries use, and a numbered entry outside the
    # subsection is an entry, not a step.
    upgrading_form = moved.replace("(*Upgrading* step 1)", "(*Upgrading* 1)")
    assert _misdirected_step_references(upgrading_form) == [(2, "*Upgrading* 1")]
    numbered = moved.replace("- `cjk_script_split` maps", "1. `cjk_script_split` maps")
    assert _misdirected_step_references(numbered) == [(2, "step 1")]


def test_the_late_lead_scan() -> None:
    late = "### Fixed\n\n- a.\n- b.\nBugs present in 0.3.0.\n\n- c.\n"
    assert _late_leads(late) == [5]
    # A lead above the bullets, and a group label between them, are in place.
    assert _late_leads("### Fixed\nBugs present in 0.3.0.\n\n- a.\n") == []
    assert _late_leads("### Fixed\n- a.\n\nQueries.\n- b.\n") == []
    # A group label not followed by its bullets is a stray lead too.
    assert _late_leads("### Fixed\n- a.\n\nQueries.\n\n- b.\n") == [4]
    # A heading starts a subsection over; link references are no prose.
    assert _late_leads("### A\n- a.\n### B\nLead.\n- b.\n\n[B]: x\n") == []


def test_the_merge_scans_pass_the_last_release() -> None:
    # The last release's section, reviewed as released, holds none of them.
    released = changelog.section(_TEXT, RELEASE)
    assert _headless_entries(released) == []
    assert _joined_tails(released) == []
    assert _late_leads(released) == []
    assert _unclosed_parentheses(released) == []
    assert _misdirected_step_references(released) == []


def test_the_line_length_scan() -> None:
    long = "x" * (MAX_LINE + 1)
    text = f"- {'y' * (MAX_LINE - 2)}\n  {long}\n| {long} |\n"
    assert _long_lines(text) == [(2, MAX_LINE + 3)]


_CUT = (
    "# Changelog\n\n## [Unreleased]\n\n## [0.3.0] - 2026-11-14\n\n### Fixed\n"
    "- A bug.\n\n## [0.2.3]\n\n- Old.\n\n"
    "[Unreleased]: https://example.invalid/compare/v0.3.0...HEAD\n"
)


def test_the_section_being_released_is_unreleased_until_a_cut_empties_it() -> None:
    # Right after a release cut the checks read the version just cut, which
    # the tag publishes, not the empty [Unreleased] above it.
    assert changelog.released_name(_CUT) == "0.3.0"
    assert changelog.section(_CUT, "0.3.0") == (
        "## [0.3.0] - 2026-11-14\n\n### Fixed\n- A bug.\n\n"
    )
    assert changelog.section(_CUT, "0.2.3") == "## [0.2.3]\n\n- Old.\n\n"
    filled = _CUT.replace("## [Unreleased]\n", "## [Unreleased]\n\n- New.\n")
    assert changelog.released_name(filled) == "Unreleased"
    assert changelog.section(filled, "Unreleased") == "## [Unreleased]\n\n- New.\n\n"
    with pytest.raises(ValueError, match="no release"):
        changelog.released_name("## [Unreleased]\n\n[Unreleased]: x\n")

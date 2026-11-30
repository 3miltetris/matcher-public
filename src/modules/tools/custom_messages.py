"""
Custom messages — shared validation + prompt building (MCP)
-----------------------------------------------------------
A "custom message" is one AI-written output column per row, described by the
person in claude.ai: what to write (`instructions`), an optional sample of the
exact output wanted (`example`), which input fields the writer sees (`columns`)
and a `word_limit`. It is the MCP form of Bulk Matching's "Custom prompts", and
is used in two places:

  • run_matching (triggers.py) — the rows are contact × grant matches and the
    job writes the column (matching_job's email pre-write step);
  • write_contact_messages (contact_messages.py) — the rows are contact-search
    results and the MCP server writes the column itself.

The two differ only in which input columns exist and which output names are
taken, so `parse()` takes both as arguments. The conversation rules (ask, get an
example, confirm with a DIFFERENT example before writing) live in the tool
docstrings and the bwco-matcher skill — code cannot enforce what happens in chat.
"""

from __future__ import annotations

import json
import re

MAX_MESSAGES = 5
MAX_INSTRUCTIONS_CHARS = 4000
MAX_EXAMPLE_CHARS = 2000
DEFAULT_WORD_LIMIT = 60
_NAME_RE = re.compile(r'^[a-z][a-z0-9_]{0,39}$')


def _as_list(v) -> list[str]:
    if isinstance(v, str):
        v = [p.strip() for p in v.split(',')]
    elif not isinstance(v, (list, tuple)):
        return []
    seen, out = set(), []
    for x in v:
        s = str(x).strip()
        if s and s not in seen:
            seen.add(s)
            out.append(s)
    return out


def parse(raw, *, allowed_columns, default_columns, reserved) -> tuple[list | None, str | None]:
    """(messages, error). `raw` is a list of dicts, one dict, or their JSON
    string (MCP tools receive a string). Each message is normalised to
    {name, instructions, example, columns, word_limit} so a confirm token can
    sign it. Empty input is ([], None)."""
    if raw in (None, '', [], ()):
        return [], None
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except ValueError:
            return None, 'custom_messages must be a JSON array of message objects'
    if isinstance(raw, dict):
        raw = [raw]
    if not isinstance(raw, list):
        return None, 'custom_messages must be a JSON array of message objects'
    if len(raw) > MAX_MESSAGES:
        return None, f'at most {MAX_MESSAGES} custom messages per request'
    allowed = tuple(allowed_columns)
    out, names = [], set()
    for i, m in enumerate(raw, 1):
        if not isinstance(m, dict):
            return None, f'custom message {i} must be an object'
        name = str(m.get('name', '') or '').strip().lower()
        if not _NAME_RE.match(name):
            return None, (f'custom message {i}: name must be a lowercase column name '
                          '(letters, digits, underscores; e.g. "intro_line")')
        if name in reserved:
            return None, f'custom message {i}: "{name}" is already an output column'
        if name in names:
            return None, f'custom message {i}: duplicate name "{name}"'
        names.add(name)
        instructions = str(m.get('instructions', '') or '').strip()
        if not instructions:
            return None, f'custom message {i} ("{name}"): instructions are required'
        if len(instructions) > MAX_INSTRUCTIONS_CHARS:
            return None, (f'custom message {i} ("{name}"): instructions exceed '
                          f'{MAX_INSTRUCTIONS_CHARS} characters')
        example = str(m.get('example', '') or '').strip()
        if len(example) > MAX_EXAMPLE_CHARS:
            return None, (f'custom message {i} ("{name}"): example exceeds '
                          f'{MAX_EXAMPLE_CHARS} characters')
        cols = _as_list(m.get('columns')) or list(default_columns)
        bad = [c for c in cols if c not in allowed]
        if bad:
            return None, (f'custom message {i} ("{name}"): unknown columns {bad}; '
                          f'choose from {list(allowed)}')
        wl = m.get('word_limit')
        try:
            word_limit = DEFAULT_WORD_LIMIT if wl in (None, '') else int(wl)
        except (TypeError, ValueError):
            return None, f'custom message {i} ("{name}"): word_limit must be a number'
        if not 1 <= word_limit <= 500:
            return None, f'custom message {i} ("{name}"): word_limit must be 1-500'
        out.append({'name': name, 'instructions': instructions, 'example': example,
                    'columns': cols, 'word_limit': word_limit})
    return out, None


def system_prompt(msg: dict, *, subject: str = 'the company and grant details') -> str:
    """The writer's system prompt for one message, with a `{word_limit}`
    placeholder left in (matching_job fills it; fill() does it here). The
    example is a style/format reference, never text to copy, so every row is
    written fresh from its own details."""
    parts = [msg['instructions'].strip()]
    if msg.get('example'):
        parts.append('Match the format, tone and length of this example exactly, '
                     f'but write it fresh from {subject} provided — never reuse '
                     "the example's specifics:\n"
                     f"<example>\n{msg['example']}\n</example>")
    parts.append('Use no more than {word_limit} words. Respond with only the '
                 'message text — no preamble, labels, quotes or notes.')
    return '\n\n'.join(parts)


def fill(system: str, word_limit: int) -> str:
    return system.replace('{word_limit}', str(int(word_limit)))


def max_tokens_for(word_limit: int) -> int:
    """~1.3 tokens/word plus headroom, never below 500, so a long message is
    not silently cut off (the response text comes back truncated, no error)."""
    return max(500, int(word_limit) * 2 + 100)

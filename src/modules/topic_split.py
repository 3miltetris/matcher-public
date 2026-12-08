"""
topic_split.py — split an omnibus grant topic into independently-embedded line items
------------------------------------------------------------------------------------
The topic-side mirror of aspect_profile.py's company-side multi-aspect split.

An NIH omnibus topic (e.g. NCATS "Preclinical Drug Discovery and Development", or a
whole institute's SBIR program) bundles many DISTINCT fundable asks — "target
identification platforms", "analytical characterization", "human-subjects research
efficiency", "bioengineering approaches" — into one `grant_summary` that is embedded
as a SINGLE vector. The averaged vector blurs into the generic theme ("drug
development in general") and retrieves generic CROs/consultants instead of the
platform companies each ask actually wants. Measured by a coworker: matching
companies against each bullet SEPARATELY found 285 companies across 4 bullets vs 92
for the whole-topic blob, only 23 overlapping, and the 4 bullets barely overlapping
each other (0-5 pairwise) — each ask is a genuinely different retrieval target the
averaged vector destroys.

This module splits a topic into a handful of `line_items` (each a distinct ask),
embeds each separately, and pulls the eligibility / budget / boilerplate OUT into
`requirements` which is NOT embedded (it dilutes the asks and does not describe the
technology a company would be matched on; it stays on the row for display and for
the LLM yes/no check). The vectors are stored FLAT alongside the existing single
`embeddings` column, exactly as aspect_profile stores `aspect_embeddings` — so an
un-split topic keeps its single-vector behaviour unchanged, and the packing helpers
(ap.pack_embeddings / ap.unpack_embeddings(col=...)) are reused verbatim.

Streamlit-free: imported by the backfill job and the ingestion paths.
"""

from __future__ import annotations

import json
import re

import numpy as np

import src.modules.aspect_profile as ap

# ── Constants ────────────────────────────────────────────────────────────────

# Reuse the aspect models + refusal-fallback list and the embedding dim, so a
# topic line-item vector is dot-product-comparable to a company aspect vector
# with no projection (both ada-002, 1536).
SPLIT_MODELS  = ap.ASPECT_MODELS
DEFAULT_MODEL = ap.DEFAULT_MODEL
EMBED_DIM     = ap.EMBED_DIM

MIN_LINE_ITEMS = 1
# A whole institute's omnibus can legitimately carry many distinct topics; the
# ceiling only guards against a runaway response, not the normal case.
MAX_LINE_ITEMS = 25

# Two line items of ONE topic whose vectors score at/above this are the same ask
# written twice (a bullet restated in the parent paragraph and again in a list).
# Reuses the aspect threshold and its reasoning (aspect_profile.py:100-131).
LINE_ITEM_MERGE_THRESHOLD = ap.ASPECT_MERGE_THRESHOLD

# ── Omnibus gate ─────────────────────────────────────────────────────────────

# Strong tokens that mark a bundle-of-asks solicitation rather than a single ask.
_OMNIBUS_TOKENS = re.compile(
    r'\b(omnibus|areas? of interest|research topics?|the following topics?'
    r'|topics? of interest|interests? (?:in|include)|subtopics?'
    r'|research areas?|program descriptions?)\b',
    re.IGNORECASE,
)
# A line that reads like a bullet: a leading marker, a numbered/lettered item, or
# a short "Topic N" / "AOI N" heading.
_BULLET_LINE = re.compile(
    r'^\s*(?:[-*•–●▪]|'      # bullet glyphs
    r'\(?[0-9]{1,2}[.)]|'                                # 1.  2)  (3)
    r'\(?[a-z][.)]|'                                     # a.  b)
    r'(?:topic|aoi|area|interest)\s+[0-9a-z]+[:.\-])',   # Topic 3:  AOI 4.4
    re.IGNORECASE,
)

# Below this the text is too short to plausibly bundle several distinct asks, so
# splitting would only burn a Claude call to return one line item.
_MIN_OMNIBUS_CHARS = 700
_MIN_BULLETS       = 3


def _topic_text(row) -> str:
    """The full text to split — grant_summary, falling back to description."""
    gs = ap._s(row.get('grant_summary') if hasattr(row, 'get') else None)
    if gs:
        return gs
    return ap._s(row.get('description') if hasattr(row, 'get') else None)


def _bullet_count(text: str) -> int:
    return sum(1 for ln in text.splitlines() if _BULLET_LINE.match(ln))


def is_omnibus(row) -> bool:
    """True when a topic plausibly bundles several distinct fundable asks and is
    therefore worth splitting. A pure cost pre-filter for the backfill — a false
    positive just yields one line item, a false negative leaves the single-blob
    behaviour. Fires on: several bullet-like lines, OR a long body, OR an explicit
    omnibus/areas-of-interest token. Short single-ask topics are skipped."""
    text = _topic_text(row)
    if len(text) < _MIN_OMNIBUS_CHARS:
        return False
    title = ap._s(row.get('title') if hasattr(row, 'get') else None)
    if _bullet_count(text) >= _MIN_BULLETS:
        return True
    if _OMNIBUS_TOKENS.search(text) or _OMNIBUS_TOKENS.search(title):
        return True
    return len(text) >= 2_500


# ── Prompt ───────────────────────────────────────────────────────────────────

_RULES = """You are a technical analyst at a firm that writes federal grant proposals. A single federal solicitation (an NIH omnibus topic, an institute's SBIR/STTR program, a DoD BAA area, a consortium call) often bundles MANY distinct fundable asks into one block of text. Your job is to split that text into the separate asks, so each can be embedded on its own and matched against the specific companies it wants — instead of averaging them into one vague vector.

Split the solicitation text below into its distinct fundable asks ("line items"), and separate out the eligibility, budget and boilerplate.

Line-item rules:
- One line item per DISTINCT technical ask: a specific technology, capability, platform, method, or application the solicitation says it wants to fund. If the text lists bullets or numbered areas of interest, each is normally its own line item.
- Ground every line item in the supplied text. Never invent asks, never generalise beyond what is written.
- "text": describe the needed capability the way the solicitation does — concrete and technical, 30-80 words. Keep the specific technology named; do NOT flatten it into the generic theme (e.g. keep "target identification and prioritization platforms", not "drug discovery").
- "keywords": 5-12 comma-separated technical terms a company working on exactly this ask would use.
- "label": at most 8 words naming the ask, distinct from every other label.
- If the text truly describes only one ask, return exactly one line item. Do not pad with restatements.

Requirements rules:
- Put eligibility, award ceilings/budget, who may apply, clinical-trial or set-aside restrictions, submission mechanics, and other boilerplate into "requirements" as short strings. These are NOT asks and will not be matched on — they are kept only to check a candidate later.
- Do not put a fundable technical ask into requirements, and do not put boilerplate into a line item.
- Return ONLY a valid JSON object. No preamble, no markdown, no code fences."""

_SHAPE = """JSON shape:
{
  "line_items": [
    {
      "label": "<<=8 words naming the ask>",
      "text": "<30-80 words, capability-style description of this specific ask>",
      "keywords": "<comma-separated technical terms>"
    }
  ],
  "requirements": [
    "<short eligibility / budget / boilerplate string>"
  ]
}"""


def build_split_system() -> str:
    return _RULES + '\n\n' + _SHAPE


def build_split_user_message(topic) -> str:
    """topic is a dict/row carrying title + grant_summary/description."""
    title  = ap._s(topic.get('title')) or 'Untitled'
    agency = ap._s(topic.get('agency')) or ap._s(topic.get('broad_agency'))
    tnum   = ap._s(topic.get('topic_number'))
    header = f'SOLICITATION\nTitle: {title}'
    if agency:
        header += f'\nAgency: {agency}'
    if tnum:
        header += f'\nTopic number: {tnum}'
    return f'{header}\n\n=== TEXT ===\n{_topic_text(topic)}'


# ── Response parsing ─────────────────────────────────────────────────────────

def _extract_json(raw: str) -> dict:
    text = re.sub(r'^```(?:json)?\s*|\s*```$', '', (raw or '').strip())
    start, end = text.find('{'), text.rfind('}')
    if start == -1 or end <= start:
        raise ValueError('no JSON object in response')
    obj = json.loads(text[start:end + 1])
    if not isinstance(obj, dict):
        raise ValueError('response JSON was not an object')
    return obj


def parse_split_response(raw: str) -> dict:
    """Parse Claude's split into {line_items:[{label,text,keywords}], requirements:[str]}.

    Drops line items missing a label or text, dedupes by lowercased label, caps at
    MAX_LINE_ITEMS. Raises ValueError only on unparseable JSON or when not a single
    usable line item survives (a topic with no extractable ask should fall back to
    the single-blob path, which the caller treats as "not split")."""
    obj   = _extract_json(raw)
    items = obj.get('line_items')
    if not isinstance(items, list):
        raise ValueError('response had no line_items array')

    seen: set[str] = set()
    out: list[dict] = []
    for it in items:
        if not isinstance(it, dict):
            continue
        label = ap._s(it.get('label'))
        text  = ap._s(it.get('text'))
        if not label or not text:
            continue
        key = label.lower()
        if key in seen:
            continue
        seen.add(key)
        out.append({
            'label':    label[:120],
            'text':     text,
            'keywords': ap._s(it.get('keywords')),
        })
        if len(out) >= MAX_LINE_ITEMS:
            break
    if not out:
        raise ValueError('no usable line items in response')

    reqs = obj.get('requirements')
    if isinstance(reqs, str):
        reqs = [reqs]
    requirements = [ap._s(r) for r in (reqs or []) if ap._s(r)]
    return {'line_items': out, 'requirements': requirements}


# ── Embedding text ───────────────────────────────────────────────────────────

def line_item_embed_text(line_item: dict) -> str:
    """Text embedded for one line item — label + description + keywords. Mirrors
    aspect_profile.aspect_embed_text so a topic ask and a company aspect are
    embedded the same way and compare cleanly."""
    parts = [ap._s(line_item.get('label')), ap._s(line_item.get('text'))]
    kw = ap._s(line_item.get('keywords'))
    if kw:
        parts.append(f'Keywords: {kw}')
    return '\n'.join(p for p in parts if p)


# ── Record fields ────────────────────────────────────────────────────────────

def build_topic_line_item_fields(line_items: list[dict], vectors,
                                  requirements: list[str] | None = None) -> dict:
    """The new topic-row columns for a split topic, packed like the aspect block.

    Stores NOTHING (n_line_items=0, empty block) unless there is at least one line
    item with a matching vector — the same guard build_profile_record uses, so a
    row never reads as "split" without the vectors needed to match it. The caller
    writes these onto the existing topic row and leaves the single `embeddings`
    column untouched as the fallback for readers that don't yet use line items."""
    line_items = list(line_items or [])
    if line_items and vectors is not None and len(vectors) == len(line_items):
        flat, n, dim = ap.pack_embeddings(vectors)
    else:
        line_items, flat, n, dim = [], [], 0, EMBED_DIM
    return {
        'line_items':           json.dumps(line_items, ensure_ascii=False),
        'line_item_labels':     ' | '.join(ap._s(li.get('label')) for li in line_items),
        'requirements':         json.dumps(list(requirements or []), ensure_ascii=False),
        'n_line_items':         int(n),
        'embedding_dim':        int(dim),
        'line_item_embeddings': flat,
    }


# ── Read-back helpers ────────────────────────────────────────────────────────

def topic_line_items(row) -> list[dict]:
    """Line-item dicts for a topic row (the `line_items` column is a JSON string).
    Empty for a topic that was never split — every reader tolerates that."""
    return ap._json_list(row, 'line_items')


def topic_requirements(row) -> list[str]:
    """Requirement strings for a topic row (JSON string). Empty when unsplit."""
    raw = row.get('requirements')
    if isinstance(raw, str):
        try:
            raw = json.loads(raw or '[]')
        except Exception:
            return []
    if isinstance(raw, np.ndarray):
        raw = list(raw)
    return [ap._s(r) for r in (raw or []) if ap._s(r)]


def unpack_line_item_embeddings(row, dtype=np.float32) -> np.ndarray:
    """(n_line_items, dim) matrix for a topic row — empty (0, dim) when unsplit."""
    return ap.unpack_embeddings(row, dtype=dtype, col='line_item_embeddings')

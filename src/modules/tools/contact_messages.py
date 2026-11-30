"""
write_contact_messages — custom messages for contact-search results (MCP)
-------------------------------------------------------------------------
The contact-search counterpart of run_matching's `custom_messages`: after
search_contacts has found companies, the person describes a message (what to
write + an example of the exact output), Claude confirms it with a different
example, and this writes one message per company per custom message.

Unlike bulk matching there is no job — at most 50 companies × 5 messages
(capped at MAX_CALLS) is a few seconds of parallel Haiku calls, so it runs
inside the tool call under the same wall-clock budget search_contacts uses
(returning before the claude.ai connector proxy gives up). Anything not
finished in time is returned as `not_written`, and the caller asks again for
just those.

What each message is written from: the company's FULL summary and first contact
name (read from the contact parquet the company came from — search results cut
summaries to 120-600 chars), the search query that found it, and an optional
free-text `note` the person gives (an event, an opportunity, an offer).

Spend is checked against and recorded in the same per-user daily ledger the
Tier-2 triggers use (triggers.add_spend), at actual token cost. A CSV of every
message is saved under contact-messages/ as the record. Streamlit-free; the
Anthropic client is injected so tests pass a fake.
"""

from __future__ import annotations

import io
import json
import random
import secrets
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from datetime import datetime

import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from src.modules import anthropic_utils as au
from src.modules.tools import _common as cm, custom_messages as cmsg, search as s
from src.modules.tools import triggers as t_trig

BUCKET = s.BUCKET
OUTPUT_PREFIX = 'contact-messages/'

MODEL = 'claude-haiku-4-5-20251001'      # the same writer matching_job uses
_PRICE_IN, _PRICE_OUT = 1.0, 5.0          # $/MTok, Haiku 4.5
_EST_PER_CALL = 0.002                     # pre-check only; actual cost is recorded

MAX_COMPANIES = 50
MAX_CALLS = 100                           # companies × messages per request
CONCURRENCY = 16
BUDGET_S = 25.0                           # the search_contacts budget, same reason
_LOOKUP_SHARE = 0.4                       # of the budget, for reading summaries
_RESULT_TEXT_CAP = 1200                   # per message in the tool result (CSV is full)

# The fields a contact message may be written from. `query` / `note` are the
# same for every row; the rest come from the company's contact rows.
COLUMNS = ('company_name', 'website', 'industry', 'company_summary',
           'first_name', 'last_name', 'query', 'note')
DEFAULT_COLUMNS = ['company_name', 'company_summary', 'query', 'note']
_LABELS = {
    'company_name': 'Company',
    'website': 'Website',
    'industry': 'Industry',
    'company_summary': 'Company summary',
    'first_name': 'Contact first name',
    'last_name': 'Contact last name',
    'query': 'What we searched for (why this company was picked)',
    'note': 'Context for this message',
}
# Output names that would collide with the CSV's own identity columns.
RESERVED = set(COLUMNS) | {'company_key', 'source', 'summary', 'errors'}

_DETAIL_COLS = ('company_name', 'companyName', 'companyWebsite', 'summary',
                'company_summary', 'segment', 'industry', 'firstName', 'lastName')


# ── input parsing ─────────────────────────────────────────────────────────────

def parse_companies(raw) -> tuple[list[dict] | None, str | None]:
    """(companies, error). `raw` is a JSON array (or list) of
    {company_key, source} objects exactly as search_contacts returned them —
    the source is required because the same key can sit in several folders."""
    if isinstance(raw, str):
        try:
            raw = json.loads(raw) if raw.strip() else []
        except ValueError:
            return None, ('companies must be a JSON array of {"company_key", '
                          '"source"} objects from search_contacts')
    if isinstance(raw, dict):
        raw = [raw]
    if not isinstance(raw, list) or not raw:
        return None, ('companies is required: a JSON array of {"company_key", '
                      '"source"} objects from search_contacts results')
    out, seen = [], set()
    for i, c in enumerate(raw, 1):
        if not isinstance(c, dict):
            return None, f'company {i} must be an object with company_key and source'
        key = str(c.get('company_key', '') or '').strip()
        src = str(c.get('source', '') or '').strip().strip('/')
        if '||' not in key or not src:
            return None, (f'company {i}: needs the company_key ("Name||https://site") '
                          'and source folder exactly as search_contacts returned them')
        if (src, key) in seen:
            continue
        seen.add((src, key))
        out.append({'company_key': key, 'source': src})
    if len(out) > MAX_COMPANIES:
        return None, f'{len(out)} companies exceeds the limit of {MAX_COMPANIES} per call'
    return out, None


# ── company material ─────────────────────────────────────────────────────────

def _clean(v) -> str:
    sv = '' if v is None else str(v).strip()
    return '' if sv.lower() in ('nan', 'none') else sv


def _read_detail_table(blob):
    """The identity + text columns of one contact parquet. Range-reads through
    blob.open() when available, so the (large) embeddings column is never
    downloaded; falls back to a full download (the test fake has no open())."""
    try:
        fh = blob.open('rb')
    except Exception:
        fh = io.BytesIO(blob.download_as_bytes())
    try:
        pf = pq.ParquetFile(fh)
        names = set(pf.schema_arrow.names)
        return pf.read(columns=[c for c in _DETAIL_COLS if c in names])
    finally:
        try:
            fh.close()
        except Exception:
            pass


def _scan_blob(gcs_client, blob_name: str, wanted: set, bucket: str) -> dict:
    """{company_key: material} for the wanted keys found in one contact parquet.
    The key is built exactly as search_contacts builds it (_contact_record), so
    a key it returned is matched here. Never raises."""
    try:
        table = _read_detail_table(gcs_client.bucket(bucket).blob(blob_name))
    except Exception:
        return {}
    cols = {c: (table.column(c).to_pylist() if c in table.schema.names else None)
            for c in _DETAIL_COLS}

    def cell(i, *cands):
        for c in cands:
            vals = cols.get(c)
            if vals is not None:
                v = _clean(vals[i])
                if v:
                    return v
        return ''

    found: dict = {}
    for i in range(table.num_rows):
        name, site = cell(i, 'company_name', 'companyName'), cell(i, 'companyWebsite')
        key = f'{name}||{site}'
        if key not in wanted:
            continue
        m = found.setdefault(key, {'company_name': name, 'website': site,
                                   'industry': '', 'company_summary': '',
                                   'first_name': '', 'last_name': ''})
        m['industry'] = m['industry'] or cell(i, 'segment', 'industry')
        summ = cell(i, 'summary', 'company_summary')
        if len(summ) > len(m['company_summary']):     # rows can be partially filled
            m['company_summary'] = summ
        first = cell(i, 'firstName')
        if first and not m['first_name']:              # first and last from one row
            m['first_name'], m['last_name'] = first, cell(i, 'lastName')
    return found


def load_material(gcs_client, companies: list[dict], *, bucket: str = BUCKET,
                  deadline: float | None = None) -> dict:
    """{(source, company_key): material} for the requested companies. The prebuilt
    contact index says which parquet each company is in (and holds a 600-char
    summary used as a fallback); parquets imported since the last index build are
    scanned too, as search_contacts does. A company found nowhere is absent."""
    from src.modules.tools import contact_index as ci
    deadline = deadline if deadline is not None else time.monotonic() + BUDGET_S
    by_source: dict[str, set] = {}
    for c in companies:
        by_source.setdefault(c['source'], set()).add(c['company_key'])

    out: dict = {}
    jobs: dict[str, tuple[str, set]] = {}       # blob name -> (source, wanted keys)
    for src, keys in by_source.items():
        blobs = [b for b in gcs_client.list_blobs(bucket, prefix=f'{s._CONTACTS_PREFIX}{src}/')
                 if b.name.endswith('.parquet')]
        entry = ci.load_index(gcs_client, src, bucket=bucket) or {}
        covered = entry.get('manifest', {}).get('blobs', {})
        meta = entry.get('meta')
        indexed_keys: set = set()
        if meta is not None and meta.num_rows:
            col = meta.column('company_key')
            mask = pc.is_in(col, value_set=pa.array(sorted(keys), type=col.type))
            for r in meta.filter(mask).to_pylist():
                k = r['company_key']
                indexed_keys.add(k)
                out.setdefault((src, k), {
                    'company_name': r.get('company_name') or '', 'website': r.get('website') or '',
                    'industry': r.get('industry') or '',
                    'company_summary': r.get('summary') or '',   # 600-char fallback
                    'first_name': '', 'last_name': ''})
                if r.get('blob'):
                    jobs.setdefault(r['blob'], (src, set()))[1].add(k)
        # Parquets the index does not cover may hold the rest (or more rows).
        stale = [b.name for b in blobs if covered.get(b.name) != str(b.generation)]
        for name in stale:
            jobs.setdefault(name, (src, set()))[1].update(keys)

    ex = ThreadPoolExecutor(max_workers=8)
    try:
        pending = {ex.submit(_scan_blob, gcs_client, name, wanted, bucket): src
                   for name, (src, wanted) in jobs.items()}
        while pending:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            done, _ = wait(pending, timeout=remaining, return_when=FIRST_COMPLETED)
            for fut in done:
                src = pending.pop(fut)
                try:
                    found = fut.result()
                except Exception:
                    found = {}
                for k, m in found.items():
                    cur = out.get((src, k))
                    if cur is None:
                        out[(src, k)] = m
                        continue
                    for f, v in m.items():
                        if f == 'company_summary':
                            if len(v) > len(cur[f]):
                                cur[f] = v
                        elif v and not cur.get(f):
                            cur[f] = v
    finally:
        ex.shutdown(wait=False, cancel_futures=True)
    return out


# ── writing ───────────────────────────────────────────────────────────────────

def _user_text(msg: dict, material: dict) -> str:
    lines = []
    for col in msg['columns']:
        val = _clean(material.get(col, ''))
        lines.append(f'{_LABELS[col]}: {val or "(not available)"}')
    return '\n'.join(lines)


def _write_one(client, msg: dict, material: dict, deadline: float) -> tuple[str, str, float]:
    """(text, error, cost_usd). Retries overload/rate-limit errors while time
    remains; a refusal or any other failure is an error for that one cell."""
    system = cmsg.fill(cmsg.system_prompt(msg, subject='the company details'),
                       msg['word_limit'])
    attempt = 0
    while True:
        try:
            resp = client.messages.create(
                model=MODEL, max_tokens=cmsg.max_tokens_for(msg['word_limit']),
                system=system,
                messages=[{'role': 'user', 'content': _user_text(msg, material)}])
            u = getattr(resp, 'usage', None)
            cost = ((getattr(u, 'input_tokens', 0) or 0) * _PRICE_IN
                    + (getattr(u, 'output_tokens', 0) or 0) * _PRICE_OUT) / 1e6
            try:
                return au.response_text(resp).strip(), '', cost
            except au.EmptyResponseError:
                # Most often a refusal; stop_reason is the field that says so.
                return '', f'no text (stop_reason={getattr(resp, "stop_reason", None)})', cost
        except Exception as e:  # noqa: BLE001
            err = str(e)
            retryable = any(x in err for x in ('429', '529', 'overloaded', 'rate_limit',
                                               'rate limit'))
            wait_s = (2 ** attempt) + random.random()
            attempt += 1
            if not retryable or attempt > 3 or time.monotonic() + wait_s >= deadline:
                return '', f'{type(e).__name__}: {err[:200]}', 0.0
            time.sleep(wait_s)


def _save_csv(gcs_client, rows: list[dict], names: list[str], bucket: str) -> str:
    run = f"{datetime.now().strftime('%Y-%m-%d_%H-%M-%S')}_{secrets.token_hex(3)}"
    path = f'{OUTPUT_PREFIX}{run}/messages.csv'
    df = pd.DataFrame([{'company_key': r['company_key'], 'company_name': r['company_name'],
                        'website': r['website'], 'source': r['source'],
                        'first_name': r['first_name'], 'last_name': r['last_name'],
                        **{n: r['_full'].get(n, '') for n in names}} for r in rows])
    gcs_client.bucket(bucket).blob(path).upload_from_string(
        df.to_csv(index=False), content_type='text/csv')
    return path


def write_contact_messages(gcs_client, client, companies, custom_messages, *,
                           query: str = '', note: str = '', email: str = '',
                           bucket: str = BUCKET, budget_s: float = BUDGET_S) -> dict:
    """Write each custom message for each company. Returns {rows, not_found,
    not_written, cost_usd, saved_to, ...} or {error}. `client` is an Anthropic
    client (or a fake with .messages.create)."""
    comps, err = parse_companies(companies)
    if err:
        return {'error': err}
    msgs, err = cmsg.parse(custom_messages, allowed_columns=COLUMNS,
                           default_columns=DEFAULT_COLUMNS, reserved=RESERVED)
    if err:
        return {'error': err}
    if not msgs:
        return {'error': 'custom_messages is required — confirm the message with the '
                         'person first, then pass it here'}
    calls = len(comps) * len(msgs)
    if calls > MAX_CALLS:
        return {'error': f'{len(comps)} companies × {len(msgs)} messages = {calls} '
                         f'messages; the limit is {MAX_CALLS} per call — split the '
                         'companies across calls'}

    # Spend is RESERVED before the Anthropic calls, not recorded after them, so it
    # mirrors the Tier-2 trigger invariant (commit before spending): a concurrent
    # call cannot slip past the cap, and a crash mid-run can only over-count, never
    # uncap. The reservation is the estimate; it is reconciled to the measured cost
    # below. A per-tool unit cap (MAX_CALLS) already bounds the number of calls.
    reserve = round(calls * _EST_PER_CALL, 6)
    if email:
        limits = t_trig.load_limits(gcs_client, bucket=bucket)
        cap = t_trig.daily_cap_for(email, limits)
        spent = t_trig.today_spend(gcs_client, email, bucket=bucket)
        # Advisory fast-fail (friendly message); the race-safe enforcement is the
        # add_spend(cap=…) immediately below.
        if spent + reserve > cap:
            return {'error': f'daily spend cap reached: ${round(spent, 2)} of your '
                             f'${round(cap, 2)} cap is already committed today'}
        try:
            t_trig.add_spend(gcs_client, email, reserve, cap=cap, bucket=bucket)
        except t_trig.SpendCapExceeded:
            return {'error': f'daily spend cap reached: a concurrent call used the '
                             f'remaining budget of your ${round(cap, 2)} cap today'}
        except Exception as e:  # noqa: BLE001
            return {'error': f'could not record spend, not writing messages: {e}'}

    start = time.monotonic()
    deadline = start + float(budget_s)
    material = load_material(gcs_client, comps, bucket=bucket,
                             deadline=start + float(budget_s) * _LOOKUP_SHARE)

    rows, not_found, tasks = [], [], []
    for c in comps:
        m = material.get((c['source'], c['company_key']))
        if m is None:
            not_found.append(c)
            continue
        m = {**m, 'query': query, 'note': note}
        row = {'company_key': c['company_key'], 'source': c['source'],
               'company_name': m.get('company_name', ''), 'website': m.get('website', ''),
               'first_name': m.get('first_name', ''), 'last_name': m.get('last_name', ''),
               '_full': {}, 'errors': {}}
        rows.append(row)
        for msg in msgs:
            tasks.append((row, msg, m))

    cost = 0.0
    finished: set = set()
    ex = ThreadPoolExecutor(max_workers=CONCURRENCY)
    try:
        pending = {ex.submit(_write_one, client, msg, m, deadline): (row, msg)
                   for row, msg, m in tasks}
        while pending:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            done, _ = wait(pending, timeout=remaining, return_when=FIRST_COMPLETED)
            for fut in done:
                row, msg = pending.pop(fut)
                try:
                    text, error, c_usd = fut.result()
                except Exception as e:  # noqa: BLE001
                    text, error, c_usd = '', f'{type(e).__name__}: {e}', 0.0
                cost += c_usd
                finished.add((id(row), msg['name']))
                row['_full'][msg['name']] = text
                if error:
                    row['errors'][msg['name']] = error
    finally:
        ex.shutdown(wait=False, cancel_futures=True)

    names = [m['name'] for m in msgs]
    not_written = sorted({r['company_key'] for r in rows
                          for n in names if (id(r), n) not in finished})
    written = sum(1 for r in rows for n in names if r['_full'].get(n))

    if email:
        # Reconcile the reservation to the measured cost (delta may be negative —
        # not every company was found / scored). The cap was already enforced on the
        # reservation, so this is best-effort: a ledger hiccup here only slightly
        # over/under-counts and must never discard messages already written.
        delta = round(cost - reserve, 6)
        if delta:
            try:
                t_trig.add_spend(gcs_client, email, delta, bucket=bucket)
            except Exception:
                pass

    saved_to = ''
    if rows:
        try:
            saved_to = _save_csv(gcs_client, rows, names, bucket)
        except Exception:
            saved_to = ''

    out_rows = []
    for r in rows:
        out = {k: r[k] for k in ('company_key', 'company_name', 'source', 'first_name')}
        out['messages'] = {n: cm.cap_text(r['_full'].get(n, ''), _RESULT_TEXT_CAP)
                           for n in names}
        if r['errors']:
            out['errors'] = r['errors']
        out_rows.append(out)

    result = {
        'messages_written': written,
        'messages_requested': calls,
        'complete': not not_written and not not_found,
        'rows': out_rows,
        'not_found': not_found,
        'not_written': not_written,
        'cost_usd': round(cost, 4),
        'saved_to': saved_to,
        'model': MODEL,
    }
    if not_written:
        result['note'] = ('the time budget ran out before every message was written; '
                          'call again with just the companies in not_written')
    if not_found:
        result.setdefault('note', '')
        result['note'] = (result['note'] + ' ' if result['note'] else '') + (
            'not_found companies were not in their source folder — re-run '
            'search_contacts and pass the company_key and source exactly as returned')
    return result

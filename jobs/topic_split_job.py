"""
topic_split_job.py — Cloud Run Job for the omnibus-topic line-item split (Stage: topic split).

Splits omnibus grant topics already in the store into independently-embedded line
items, so a company that fits ONE specific ask inside a bundled NIH/BAA/consortium
topic is matched against that ask rather than against an averaged whole-topic blob.
The topic-side mirror of client-profile-job: same skeleton (concurrency, graceful
time budget, refusal fallback to the other model, checkpointed status) but it writes
new columns back onto the EXISTING topic parquets in place (via the generation-
guarded read_modify_write), rather than upserting a single profile store.

For each topic parquet under data/all-topics/processed/<folder>/:
  1. Load + normalize, find omnibus rows (topic_split.is_omnibus) not already split
     (unless force_resplit)
  2. Claude splits each into {line_items:[{label,text,keywords}], requirements:[...]}
  3. Embed each line item (ada-002, 1536 — dot-comparable to company aspect vectors),
     fold near-identical line items together
  4. Pack the flat line_item_embeddings block + JSON columns, write them back onto
     the matching rows of that blob, leaving the single `embeddings` column untouched

Usage:
    python jobs/topic_split_job.py topic-split-configs/<run_id>.json

Environment variables (injected by Cloud Run from Secret Manager):
    ANTHROPIC_API_KEY, OPENAI_API_KEY

Config schema:
{
  "run_id":        "topic_split_2026-12-08_10-30-00",
  "folders":       ["HHS", "NCATS"],   // processed/ subfolders; empty/absent = all
  "model":         "claude-sonnet-4-6",
  "concurrency":   4,
  "max_topics":    null,               // cap topics split this run (cost guard); null = no cap
  "force_resplit": false,              // re-split topics that already have line items
  "dry_run":       false
}
"""

import io
import json
import os
import sys
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime

import pandas as pd
import tiktoken
from anthropic import Anthropic
from google.cloud import storage
from openai import OpenAI

import src.modules.anthropic_utils as au
import src.modules.aspect_profile as ap
import src.modules.gcs_write as gw
import src.modules.grant_utils as gu
import src.modules.topic_split as ts

# ── Constants ──────────────────────────────────────────────────────────────────

_BUCKET        = ap.BUCKET
_TOPICS_PREFIX = 'data/all-topics/processed/'
_STATUS_PREFIX = 'topic-split-jobs/'

_TOKEN_LIMIT     = 7_500
_DEFAULT_WORKERS = 4
_MAX_WORKERS     = 8
_MAX_BUILT_REPORT = 400

# Graceful budget: stop before Cloud Run's hard task timeout kills the container,
# which would lose the status file and leave the UI polling forever. Remaining
# candidates come back as deferred for a re-run.
_TASK_TIMEOUT_S    = 14_400
_DEADLINE_MARGIN_S = 300

# Approximate USD per 1M tokens, for the informational cost readout only (the
# figure bounds expectation; it is not billing). Keep in step with the models in
# ap.ASPECT_MODELS if they change.
_PRICE = {
    'claude-sonnet-4-6':          (3.0, 15.0),
    'claude-haiku-4-5-20251001':  (1.0,  5.0),
}


# ── Secrets / GCS ──────────────────────────────────────────────────────────────

def _get_secret(name: str) -> str:
    env_var = name.upper().replace('-', '_')
    val = os.environ.get(env_var, '')
    if not val:
        raise RuntimeError(f'Environment variable {env_var} is not set.')
    return val


def _write_status(client: storage.Client, run_id: str, payload: dict) -> None:
    client.bucket(_BUCKET).blob(f'{_STATUS_PREFIX}{run_id}/status.json').upload_from_string(
        json.dumps(payload), content_type='application/json'
    )


# ── Embedding ──────────────────────────────────────────────────────────────────

def _get_embedding(text: str, oai: OpenAI, encoding: tiktoken.Encoding) -> list[float]:
    text = text.strip()
    if not text:
        raise ValueError('nothing to embed')
    words = text.split()
    while len(encoding.encode(text)) > _TOKEN_LIMIT:
        words = words[:-5]
        if not words:
            raise ValueError('nothing left to embed after token reduction')
        text = ' '.join(words)
    return oai.embeddings.create(
        input=[text], model='text-embedding-ada-002'
    ).data[0].embedding


# ── Claude ─────────────────────────────────────────────────────────────────────

def _fallback_model(model: str) -> str | None:
    others = [m for m in ts.SPLIT_MODELS if m != model]
    return others[0] if others else None


def _claude_split(anth: Anthropic, model: str, system: str, user_msg: str):
    """One Claude split with one strict-JSON retry and a refusal fallback to the
    other supported model. Returns (parsed, model_used, usage) where usage is
    (input_tokens, output_tokens) summed across the attempts that billed.

    Mirrors client_profile_job._claude_json: a refusal is deterministic for the
    same model+material, so it falls back to the other model rather than burning a
    second identical call; bad JSON twice is a prompt/material problem another model
    would not fix, so it stops."""
    last_err   = None
    fallback   = _fallback_model(model)
    candidates = [model] + ([fallback] if fallback else [])
    in_tok = out_tok = 0

    for current in candidates:
        refused = False
        for attempt in range(2):
            content = user_msg if attempt == 0 else (
                user_msg + '\n\nYour previous response was not valid JSON. '
                           'Return ONLY the valid JSON object.'
            )
            resp = anth.messages.create(
                model=current, max_tokens=8000, system=system,
                messages=[{'role': 'user', 'content': content}],
            )
            try:
                in_tok  += int(resp.usage.input_tokens)
                out_tok += int(resp.usage.output_tokens)
            except Exception:
                pass
            if resp.stop_reason == 'max_tokens':
                raise ValueError('Claude hit the output token limit')
            if resp.stop_reason == 'refusal':
                last_err = ValueError(f'{current} declined to answer (stop_reason=refusal)')
                refused  = True
                break
            try:
                return (ts.parse_split_response(au.response_text(resp)),
                        current, (in_tok, out_tok))
            except ValueError as e:
                last_err = e
        if not refused:
            break
    raise ValueError(f'invalid response twice: {last_err}')


# ── Topic identity (for write-back) ──────────────────────────────────────────

def _topic_key(row) -> str:
    tn    = ap._s(row.get('topic_number'))
    title = ' '.join(ap._s(row.get('title')).split()).lower()
    return f'{tn}::{title}'


def _key_mask(df: pd.DataFrame, key: str) -> pd.Series:
    return df.apply(lambda r: _topic_key(r) == key, axis=1)


# ── Main ────────────────────────────────────────────────────────────────────────

def main(config_blob_path: str) -> None:
    gcs = storage.Client()

    print(f'Loading config from {config_blob_path}', flush=True)
    config = json.loads(gcs.bucket(_BUCKET).blob(config_blob_path).download_as_text())

    # 'daily' is the Cloud Scheduler sentinel — a static trigger body can't carry
    # a timestamp, so stamp one here (like sam-gov/deep-research daily) and the
    # status file gets its own path per run instead of overwriting daily/.
    run_id      = config['run_id']
    if run_id == 'daily':
        run_id = f"topic_split_{datetime.now().strftime('%Y-%m-%d_%H-%M-%S')}"
    want_folders = [str(f).strip('/') for f in (config.get('folders') or []) if str(f).strip('/')]
    model       = config.get('model', ts.DEFAULT_MODEL)
    workers     = max(1, min(_MAX_WORKERS, int(config.get('concurrency', _DEFAULT_WORKERS))))
    max_topics  = config.get('max_topics')
    max_topics  = int(max_topics) if max_topics else None
    force       = bool(config.get('force_resplit', False))
    dry_run     = bool(config.get('dry_run', False))

    deadline      = time.monotonic() + (_TASK_TIMEOUT_S - _DEADLINE_MARGIN_S)
    stopped_early = None

    anth     = Anthropic(api_key=_get_secret('anthropic-api-key'))
    oai      = OpenAI(api_key=_get_secret('openai-api-key'))
    encoding = tiktoken.get_encoding('cl100k_base')
    system   = ts.build_split_system()

    # Group topic blobs by folder (one cheap list call).
    by_folder: dict[str, list] = {}
    for blob in gcs.list_blobs(_BUCKET, prefix=_TOPICS_PREFIX):
        if not blob.name.endswith('.parquet'):
            continue
        rest   = blob.name[len(_TOPICS_PREFIX):]
        folder = rest.split('/', 1)[0] if '/' in rest else ''
        if not folder or (want_folders and folder not in want_folders):
            continue
        by_folder.setdefault(folder, []).append(blob)

    blobs_total = sum(len(v) for v in by_folder.values())
    blobs_done  = 0
    topics_split = topics_err = topics_done = line_items_total = 0
    in_tok = out_tok = embeds = 0
    built:    list[dict] = []
    errors:   list[str]  = []
    warnings: list[str]  = []
    deferred_count = 0
    cap_reached = False

    def _cost() -> float:
        ci, co = _PRICE.get(model, (3.0, 15.0))
        return round(in_tok / 1e6 * ci + out_tok / 1e6 * co, 4)

    def _status(state: str) -> dict:
        return {
            'run_id':           run_id, 'state': state, 'dry_run': dry_run,
            'model':            model, 'folders': want_folders or sorted(by_folder),
            'blobs_total':      blobs_total, 'blobs_done': blobs_done,
            'topics_split':     topics_split, 'topics_errored': topics_err,
            'topics_deferred':  deferred_count, 'line_items_total': line_items_total,
            'input_tokens':     in_tok, 'output_tokens': out_tok,
            'embeddings':       embeds, 'cost_usd': _cost(),
            'built':            built[:_MAX_BUILT_REPORT],
            'errors':           errors[:200], 'warnings': warnings[:200],
            'stopped_early':    stopped_early, 'error': None,
        }

    def _split_one(folder: str, row) -> dict:
        """Worker thread. Never raises — the outcome is the return. Returns the
        split fields keyed by topic identity so the blob write-back can re-locate
        the row in the fresh frame."""
        title = ap._s(row.get('title')) or ap._s(row.get('topic_number')) or '(untitled)'
        key   = _topic_key(row)
        if time.monotonic() > deadline:
            return {'key': key, 'title': title, 'folder': folder, 'outcome': 'deferred'}
        try:
            parsed, model_used, usage = _claude_split(
                anth, model, system, ts.build_split_user_message(row))
            line_items = parsed['line_items']
            vectors = [_get_embedding(ts.line_item_embed_text(li), oai, encoding)
                       for li in line_items]
            line_items, vectors, merges = ap.merge_similar_aspects(
                line_items, vectors, ts.LINE_ITEM_MERGE_THRESHOLD)
            # merge_similar_aspects adds a stray 'markets' key (line items have no
            # markets) — drop it so the stored JSON stays {label,text,keywords[,merged_from]}.
            for li in line_items:
                li.pop('markets', None)
            fields = ts.build_topic_line_item_fields(
                line_items, vectors, parsed['requirements'])
            return {'key': key, 'title': title, 'folder': folder, 'outcome': 'split',
                    'fields': fields, 'n_line_items': fields['n_line_items'],
                    'labels': fields['line_item_labels'], 'merges': merges,
                    'model_used': model_used, 'usage': usage,
                    'n_embeds': len(vectors)}
        except Exception as e:
            traceback.print_exc()
            return {'key': key, 'title': title, 'folder': folder, 'outcome': 'error',
                    'note': str(e)[:300]}

    print(f'Scanning {blobs_total} blob(s) across {len(by_folder)} folder(s); '
          f'model={model}, workers={workers}, force_resplit={force}, '
          f'max_topics={max_topics}', flush=True)
    _write_status(gcs, run_id, _status('running'))

    for folder in sorted(by_folder):
        if cap_reached or stopped_early:
            break
        for blob in by_folder[folder]:
            if cap_reached or time.monotonic() > deadline:
                stopped_early = stopped_early or ('cap' if cap_reached else 'timeout')
                break
            try:
                df = pd.read_parquet(io.BytesIO(blob.download_as_bytes()))
            except Exception as e:
                errors.append(f'{blob.name}: read failed: {e}')
                blobs_done += 1
                continue
            df = gu.normalize_grant_columns(df)

            candidates = []
            for _, row in df.iterrows():
                if max_topics and (topics_split + len(candidates)) >= max_topics:
                    cap_reached = True
                    break
                already = int(row.get('n_line_items') or 0) > 0
                if ts.is_omnibus(row) and (force or not already):
                    candidates.append(row)

            if not candidates:
                blobs_done += 1
                continue

            updates: dict[str, dict] = {}
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futures = {pool.submit(_split_one, folder, r): r for r in candidates}
                for fut in as_completed(futures):
                    res = fut.result()
                    topics_done += 1
                    if res['outcome'] == 'split':
                        updates[res['key']] = res['fields']
                        topics_split += 1
                        line_items_total += res['n_line_items']
                        embeds += res['n_embeds']
                        ui, uo = res['usage']
                        in_tok += ui
                        out_tok += uo
                        if res.get('model_used') and res['model_used'] != model:
                            warnings.append(
                                f'{res["title"]}: {model} declined — split with '
                                f'{res["model_used"]} instead')
                        for m in (res.get('merges') or []):
                            warnings.append(f'{res["title"]}: merged line items {m}')
                        if len(built) < _MAX_BUILT_REPORT:
                            built.append({'folder': folder, 'title': res['title'],
                                          'n_line_items': res['n_line_items'],
                                          'labels': res['labels']})
                        print(f'  [{folder}] {res["title"]} → {res["n_line_items"]} '
                              f'line items', flush=True)
                    elif res['outcome'] == 'deferred':
                        stopped_early = 'timeout'
                        deferred_count += 1
                    else:
                        topics_err += 1
                        errors.append(f'{res["title"]}: {res.get("note") or "failed"}')

            if updates and not dry_run:
                try:
                    gw.read_modify_write(
                        blob,
                        lambda d: gw.apply_column_updates(
                            gu.ensure_line_item_columns(d) if d is not None else d,
                            updates, _key_mask),
                        content_type='application/octet-stream')
                except Exception as e:
                    errors.append(f'{blob.name}: write-back failed: {e}')

            blobs_done += 1
            _write_status(gcs, run_id, _status('running'))

    _write_status(gcs, run_id, _status('complete'))
    print(f'\nDone. {topics_split} topic(s) split into {line_items_total} line '
          f'items, {topics_err} errored, {deferred_count} deferred, '
          f'cost≈${_cost()}.', flush=True)


if __name__ == '__main__':
    if len(sys.argv) < 2:
        print('usage: python jobs/topic_split_job.py <config_blob_path>', flush=True)
        sys.exit(1)
    try:
        main(sys.argv[1])
    except Exception as exc:
        traceback.print_exc()
        try:
            run_id = json.loads(
                storage.Client().bucket(_BUCKET)
                .blob(sys.argv[1]).download_as_text()).get('run_id', 'unknown')
            _write_status(storage.Client(), run_id,
                          {'run_id': run_id, 'state': 'error', 'error': str(exc)[:500]})
        except Exception:
            pass
        sys.exit(1)

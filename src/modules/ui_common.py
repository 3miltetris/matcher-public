"""
Shared Streamlit-side plumbing
------------------------------
The single home for the GCS / Cloud Run boilerplate that was copy-pasted
across views/: 17 spellings of the storage-client builder, the bucket name
written out in 14 files, and byte-identical write-config / trigger-job /
poll-status helpers in 7.

Streamlit-only, like access_control.py — it reads st.secrets and is never
imported by anything under jobs/. Note the deliberate non-coupling with
src/modules/aspect_profile.py: that module is Streamlit-free because the
Cloud Run jobs import it, so it keeps its own BUCKET/CLIENTS_PREFIX rather
than importing them from here. Two definitions of the literal is the
intended end state, down from fourteen.
"""

import io
import json
from datetime import datetime, timezone

import pandas as pd
import streamlit as st
from google.cloud import storage
from google.oauth2 import service_account

import src.modules.pools as pl

# The Cloud Run job trio lives in the Streamlit-free job_control.py so jobs and
# the MCP server can trigger jobs too; re-exported here so views keep calling
# uc.write_job_config / uc.trigger_job / uc.poll_status / uc.job_name unchanged.
from src.modules.job_control import (  # noqa: F401
    BUCKET,
    job_name,
    poll_status,
    trigger_job,
    write_job_config,
)

# ── Constants ──────────────────────────────────────────────────────────────

TOPICS_PREFIX   = 'data/all-topics/processed/'
AWARDS_PREFIX   = 'data/all-topics/awards/'
CONTACTS_PREFIX = 'data/all-contacts/'
CLIENTS_PREFIX  = 'data/all-contacts/clients/'
PROSPECTS_PREFIX = pl.PROSPECTS_PREFIX
RESUMES_PREFIX  = 'data/resumes/'


# ── Auth ───────────────────────────────────────────────────────────────────

def get_credentials():
    """Service-account credentials from st.secrets.

    Kept separate from get_storage_client() because run_v2.JobsClient needs
    the raw credentials object, not a storage client.
    """
    return service_account.Credentials.from_service_account_info(
        st.secrets['gcp_service_account']
    )


def get_storage_client() -> storage.Client:
    return storage.Client(credentials=get_credentials())


# ── Pool selector ──────────────────────────────────────────────────────────

def pool_selector(
    state_key: str,
    *,
    label: str = 'Company pool',
    help: str | None = None,
    pools: list[str] | None = None,
    horizontal: bool = True,
    clears: tuple[str, ...] = (),
) -> str:
    """The Clients / Prospects radio shared by every pool-aware view.

    `clears` names the session-state keys holding data loaded for the previous
    pool (cached frames, directories, selections). They are dropped the run the
    selection changes — before the view reads them further down the script — so
    switching pool can never leave one pool's companies on screen under the
    other pool's heading.

    A cleared key is REMOVED, not set to None (that is what also resets a
    widget bound to it), and a view's `if _k not in st.session_state` init
    block has already run by the time the radio is drawn. Every later read of
    a cleared key must therefore go through `st.session_state.get(k)` —
    attribute access raises AttributeError on the first pool switch.
    """
    return _pool_radio(
        state_key, list(pools or pl.POOL_KEYS), label, help, horizontal, clears
    )


POOL_SCOPE_BOTH = 'both'


def pool_scope_selector(
    state_key: str,
    *,
    label: str = 'Company pool',
    help: str | None = None,
    horizontal: bool = True,
    clears: tuple[str, ...] = (),
) -> list[str]:
    """Same selector with a "Both" option, returning a LIST of pool keys.

    For the read-only views — matching and export — where running over clients
    and prospects together is meaningful. The write-side views deliberately do
    not offer this: an edit, a build or a delete has to land in exactly one
    store.

    `clears` behaves exactly as in pool_selector above — read that note before
    adding a key, a cleared key is removed and must be read with `.get()`.
    """
    choice = _pool_radio(
        state_key, list(pl.POOL_KEYS) + [POOL_SCOPE_BOTH],
        label, help, horizontal, clears,
        fmt=lambda k: '🏢🎯 Both' if k == POOL_SCOPE_BOTH else pl.display(k),
    )
    return list(pl.POOL_KEYS) if choice == POOL_SCOPE_BOTH else [choice]


def _pool_radio(state_key, options, label, help, horizontal, clears, fmt=None):
    prev_key = f'{state_key}__prev'
    prev = st.session_state.get(prev_key)

    selected = st.radio(
        label, options, format_func=fmt or pl.display, horizontal=horizontal,
        key=state_key, help=help,
    )
    if prev is not None and selected != prev:
        for k in clears:
            st.session_state.pop(k, None)
    st.session_state[prev_key] = selected
    return selected


# ── GCS reads ──────────────────────────────────────────────────────────────

def list_prefixes(client: storage.Client, prefix: str) -> list[str]:
    """The immediate sub-'folders' of a prefix, e.g. the agency short-codes
    under data/all-topics/processed/. The blobs iterator must be consumed
    before .prefixes is populated."""
    try:
        blobs = client.list_blobs(BUCKET, prefix=prefix, delimiter='/')
        list(blobs)
        return sorted(p.replace(prefix, '').strip('/') for p in blobs.prefixes)
    except Exception as e:
        st.error(f'Failed to list GCS prefixes under `{prefix}`: {e}')
        return []


def load_parquets_from_prefix(
    client: storage.Client, prefix: str
) -> pd.DataFrame:
    """Concatenate every .parquet under a prefix. Empty frame if none."""
    frames = [
        pd.read_parquet(io.BytesIO(blob.download_as_bytes()))
        for blob in client.list_blobs(BUCKET, prefix=prefix)
        if blob.name.endswith('.parquet')
    ]
    frames = [f for f in frames if not f.empty]
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


# Cloud Run job plumbing (write_job_config / trigger_job / poll_status /
# job_name) is imported from src.modules.job_control at the top of this file.


# ── Grant-topic partitions ───────────────────────────────────────────────────
#
# A *partition* is a named, user-editable grouping of the agency folders under
# data/all-topics/processed/, so experimental topic sources (Air Force email
# solicitations, non-US grants, one-off batches) can be matched in isolation
# without polluting the main pool. This is a PURELY STREAMLIT-SIDE convenience:
# the mapping lives in one JSON blob, nothing moves in GCS, and the matching job
# and MCP never see it — a partition just narrows the flat `agencies` list the
# Bulk Matching / Grant Search views already build.
#
# Each agency folder belongs to exactly one partition. Any folder not named in
# `assignments` (a brand-new import, or one whose partition was deleted) resolves
# to MAIN_POOL, which is always present and can never be renamed or deleted — so
# a read failure or a missing blob fails safe to "everything in the main pool".

MAIN_POOL       = 'Main pool'
PARTITIONS_BLOB = 'data/all-topics/partitions.json'


def load_partitions(client: storage.Client) -> dict:
    """{'partitions': [...], 'assignments': {agency: partition}}.

    MAIN_POOL is guaranteed present and first. A missing blob or any read error
    fails safe to every folder in the main pool.
    """
    fallback = {'partitions': [MAIN_POOL], 'assignments': {}}
    try:
        blob = client.bucket(BUCKET).blob(PARTITIONS_BLOB)
        if not blob.exists():
            return fallback
        data = json.loads(blob.download_as_text())
    except Exception:
        return fallback

    names = [str(n) for n in data.get('partitions', []) if str(n).strip()]
    # MAIN_POOL first, de-duplicated, order otherwise preserved.
    ordered = [MAIN_POOL] + [n for n in names if n != MAIN_POOL]
    seen, partitions = set(), []
    for n in ordered:
        if n not in seen:
            seen.add(n)
            partitions.append(n)

    assignments = {
        str(k): str(v)
        for k, v in (data.get('assignments') or {}).items()
        if str(v).strip()
    }
    return {'partitions': partitions, 'assignments': assignments}


def save_partitions(client: storage.Client, data: dict,
                    user_email: str | None = None) -> None:
    """Persist the partition map, stamping updated_at/updated_by. Drops any
    MAIN_POOL assignments (MAIN_POOL is the implicit default, never stored)."""
    partitions = [MAIN_POOL] + [
        n for n in data.get('partitions', []) if n and n != MAIN_POOL
    ]
    assignments = {
        k: v for k, v in (data.get('assignments') or {}).items()
        if v and v != MAIN_POOL
    }
    payload = {
        'partitions':  partitions,
        'assignments': assignments,
        'updated_at':  datetime.now(timezone.utc).isoformat(),
        'updated_by':  user_email or '',
    }
    client.bucket(BUCKET).blob(PARTITIONS_BLOB).upload_from_string(
        json.dumps(payload, indent=2), content_type='application/json'
    )


def partition_of(agency: str, data: dict) -> str:
    """The partition an agency folder belongs to — MAIN_POOL when unlisted or
    when its stored partition no longer exists."""
    name = data.get('assignments', {}).get(agency, MAIN_POOL)
    return name if name in data.get('partitions', [MAIN_POOL]) else MAIN_POOL


def agencies_in_partition(name: str, all_agencies: list, data: dict) -> list:
    """The agency folders in a partition, in `all_agencies` order. For MAIN_POOL
    this is every folder that resolves to MAIN_POOL (unlisted or dangling ones
    included), which is what makes a default run exclude experimental folders."""
    return [a for a in all_agencies if partition_of(a, data) == name]


def partition_names(data: dict) -> list:
    """Partition names with MAIN_POOL first."""
    return [MAIN_POOL] + [n for n in data.get('partitions', []) if n != MAIN_POOL]

"""
Matcher MCP server — Tier 1 (read-only) (Phase 5)
=================================================
A public, streamable-HTTP MCP server the BW&CO team reaches from claude.ai as a
custom connector, to search the Matcher and check what the scheduled pipeline
produced without opening Streamlit. Tier 1 is READ-ONLY: no triggers (Tier 2),
no writes (Tier 3), no admin operations.

Design (see docs/spikes/mcp-connector.md for the researched answers):
  • Transport: streamable HTTP, served at /mcp, run STATELESS
    (stateless_http=True, json_response=True — see the __main__ block). No
    Mcp-Session-Id, no per-instance session memory, so any Cloud Run instance can
    serve any request; required because the service runs >1 instance with no
    session affinity and scales to zero. Discovery via
    /.well-known/oauth-protected-resource (RFC 9728); DCR per RFC 7591.
  • Auth: FastMCP `GoogleProvider` bridges Google (no DCR) to Claude (expects
    DCR), runs the Google login and issues the server's own JWT. The BW&CO
    restriction is layered on top in auth.py — GoogleProvider alone admits any
    Google account.
  • Tools: thin wrappers over the tested, transport-agnostic functions in
    src/modules/tools/ (+ company_lookup). Each wrapper gates on a verified BW&CO
    actor, caps its output, and writes one audit line.

The tool LOGIC lives in src/modules/tools and is unit-tested there; this module
is the wiring. `fastmcp` is imported lazily inside build_server so the module
imports cleanly without the dependency (tests exercise auth.py / audit.py, not a
live server). Run locally:
    pip install "fastmcp>=3.3,<4"
    MCP_DEV=1 python -m services.matcher_mcp.main        # dev identity, no OAuth
    # point the MCP Inspector at http://127.0.0.1:8080/mcp
"""

from __future__ import annotations

import json
import os
import threading

from google.cloud import storage

from services.matcher_mcp import audit as au, auth
from src.modules.tools import (
    attention as t_att, company_lookup as t_co, contact_messages as t_cmsg,
    match_options as t_mo,
    onboarding as t_ob, runs as t_runs, search as t_search, triggers as t_trig,
)

_BUCKET = 'cc-matcher-bucket-jeg-v1'
_EMBED_MODEL = 'text-embedding-ada-002'


# ── shared context (storage + query embedder) ────────────────────────────────

def _storage() -> storage.Client:
    return storage.Client()  # ADC on Cloud Run


def _confirm_secret() -> str:
    """The HMAC key the Tier-2 confirm tokens are signed with. Required in
    production (a Secret Manager secret mounted as MCP_CONFIRM_SECRET) so a token
    minted by one Cloud Run instance verifies on another; a fixed dev key in
    MCP_DEV so the Inspector can exercise the two-step locally."""
    s = os.environ.get('MCP_CONFIRM_SECRET', '')
    if not s and os.environ.get('MCP_DEV') == '1':
        return 'mcp-dev-confirm-secret'
    return s


def _make_embed_query():
    """embed_query(text) -> list[float] using text-embedding-ada-002, the model
    every stored vector was built with. Built once; reused across calls."""
    from openai import OpenAI
    client = OpenAI(api_key=os.environ['OPENAI_API_KEY'])

    def embed_query(text: str) -> list[float]:
        resp = client.embeddings.create(model=_EMBED_MODEL, input=text or '')
        return list(resp.data[0].embedding)

    return embed_query


def _prewarm_contact_index(gcs) -> None:
    """Start loading the search_contacts index (~1 GB of float16 vectors across
    sources) on a daemon thread at boot. A cold load measured ~20s; matcher-mcp
    scales to zero, so without this the first search_contacts after idle pays it
    inside the call's 25s budget. Started here, it overlaps the OAuth/initialize
    handshake claude.ai does before any tool call. Best-effort: a failure just
    leaves the first query to load the index itself."""
    def _run():
        try:
            from src.modules.tools import _common as cm, contact_index as ci
            for src in cm.list_subfolders(gcs, ci.INDEX_PREFIX, bucket=_BUCKET):
                ci.load_index(gcs, src, bucket=_BUCKET)
        except Exception:  # noqa: BLE001
            pass
    threading.Thread(target=_run, name='contact-index-prewarm', daemon=True).start()


# ── FastMCP auth + claims integration point ──────────────────────────────────

def _oauth_client_storage():
    """Persistent, encrypted store for the OAuth proxy's state — the DCR client
    registration claude.ai creates AND the mapping from the server's own tokens to
    the upstream Google tokens.

    Why this exists: FastMCP's OAuthProxy keeps that state IN MEMORY by default,
    and on Linux it also signs its JWTs with a salt generated fresh at process
    start. matcher-mcp runs multiple instances (--min-instances 1 --max-instances 4)
    with no session affinity, and every redeploy or instance recycle starts a fresh
    process, so in-memory state is neither shared across instances nor guaranteed to
    survive a restart — the token claude.ai still holds then resolves to nothing
    (`invalid_grant` on refresh) on any instance that did not mint it, and claude.ai
    is forced to run the whole Google login again. That is the "reconnect every
    time" symptom. A stable signing key alone is NOT enough: the refresh token is
    only a reference into this store, so the store has to survive the restart too.

    Firestore is serverless (ADC on Cloud Run, no always-on instance) and
    effectively free at this volume. Values are encrypted at rest with a Fernet
    key so the upstream Google tokens never sit in Firestore in plaintext;
    raise_on_decryption_error=False means a rotated key degrades to a one-time
    re-auth instead of 500-ing the token endpoint. Returns None only when the
    encryption key is absent (dev/misconfig) — the caller treats that as fatal in
    production."""
    enc_key = os.environ.get('MCP_STORAGE_ENCRYPTION_KEY', '')
    if not enc_key:
        return None
    # Lazy imports (like fastmcp/openai) so the module import graph — and the
    # Dockerfile's import smoke check — does not need these at import time.
    from key_value.aio.stores.firestore import (
        FirestoreStore, FirestoreV1KeySanitizationStrategy,
        FirestoreV1CollectionSanitizationStrategy)
    from key_value.aio.wrappers.encryption import FernetEncryptionWrapper
    from cryptography.fernet import Fernet

    store = FirestoreStore(
        project=os.environ.get('GOOGLE_CLOUD_PROJECT') or 'cc-matcher-v1',
        default_collection='mcp_oauth',
        # OAuthProxy keys an entry by the OAuth client_id, which for claude.ai is a
        # URL ("https://claude.ai/oauth/..."). A Firestore document id cannot
        # contain '/', so without this the authorize handler 500s with
        # "Document name ... lacks a collection id". These Firestore-specific
        # strategies make the id slash-free (and length-safe) deterministically.
        key_sanitization_strategy=FirestoreV1KeySanitizationStrategy(),
        collection_sanitization_strategy=FirestoreV1CollectionSanitizationStrategy(),
    )
    key = enc_key.encode() if isinstance(enc_key, str) else enc_key
    return FernetEncryptionWrapper(store, fernet=Fernet(key),
                                   raise_on_decryption_error=False)


def _build_auth():
    """GoogleProvider for production; None in MCP_DEV (no OAuth, dev identity).

    Production passes a STABLE `jwt_signing_key` and a persistent `client_storage`
    (see _oauth_client_storage) so OAuth state survives Cloud Run cold starts and
    the connector does not have to be reconnected on every use. Both are required:
    the service fails to boot (loudly) if either is missing, rather than silently
    reverting to the ephemeral in-memory behaviour.

    Verify the GoogleProvider kwargs against the installed fastmcp on first deploy
    (the house 'check the signature before trusting it' rule). We do that check
    here at boot too: if the installed fastmcp is too old to accept these kwargs,
    raise a clear upgrade message instead of a bare TypeError or (worse) silently
    dropping them."""
    if os.environ.get('MCP_DEV') == '1':
        return None
    from fastmcp.server.auth.providers.google import GoogleProvider

    signing_key = os.environ.get('MCP_JWT_SIGNING_KEY', '')
    storage = _oauth_client_storage()
    if not signing_key or storage is None:
        missing = [n for n, ok in (
            ('MCP_JWT_SIGNING_KEY', signing_key),
            ('MCP_STORAGE_ENCRYPTION_KEY', storage is not None)) if not ok]
        raise RuntimeError(
            'matcher-mcp OAuth persistence is not configured: missing '
            f'{", ".join(missing)}. Without it the connector reverts to '
            '"reconnect every time" (see docs/matcher-in-claude.md §Persistent '
            'OAuth). Mount the secrets, or set MCP_DEV=1 for local dev only.')

    import inspect
    unsupported = ({'jwt_signing_key', 'client_storage'}
                   - set(inspect.signature(GoogleProvider.__init__).parameters))
    if unsupported:
        raise RuntimeError(
            f"installed fastmcp's GoogleProvider lacks {sorted(unsupported)}; bump "
            'fastmcp in requirements.matcher_mcp.txt to a version with persistent '
            'OAuth storage (then re-verify the signature per the house rule).')

    return GoogleProvider(
        client_id=os.environ['GOOGLE_CLIENT_ID'],
        client_secret=os.environ['GOOGLE_CLIENT_SECRET'],
        base_url=os.environ['MCP_BASE_URL'],  # the server's own public URL
        # GoogleProvider requests NO user info by default — without the email
        # scope the email claim is absent and the BW&CO gate fails closed on
        # every caller. openid + userinfo.email are the minimum the gate needs.
        required_scopes=['openid', 'https://www.googleapis.com/auth/userinfo.email'],
        # The OAuth callback path the Google client must list as its authorized
        # redirect URI: {MCP_BASE_URL}/auth/callback.
        redirect_path='/auth/callback',
        # Stable across restarts so issued tokens stay valid; the store keeps the
        # token<->Google mapping and DCR registrations so refresh survives too.
        jwt_signing_key=signing_key,
        client_storage=storage,
    )


def _current_claims() -> dict:
    """The verified Google claims for the in-flight request, from FastMCP's auth
    dependency. THE integration point: the attribute carrying the ID-token claims
    differs across fastmcp versions, so this reads a few known shapes and fails
    closed. Confirm against the installed fastmcp on first deploy."""
    try:
        from fastmcp.server.dependencies import get_access_token
        tok = get_access_token()
    except Exception:
        return {}
    if tok is None:
        return {}
    for attr in ('claims', 'extra', 'user'):
        val = getattr(tok, attr, None)
        if isinstance(val, dict) and ('email' in val or 'email_verified' in val):
            return val
    # Some providers expose the fields directly on the token object.
    email = getattr(tok, 'email', None)
    if email:
        return {'email': email, 'email_verified': getattr(tok, 'email_verified', True)}
    return {}


# ── tool wrapper: actor gate + call + output cap + audit ──────────────────────

def _emit(result) -> str:
    """Serialise a tool result to a JSON string capped at the connector's result
    budget (20k chars); halve the longest list field until it fits and say so."""
    text = json.dumps(result, default=str)
    if len(text) <= 20_000:
        return text
    if isinstance(result, dict):
        trimmed = dict(result)
        while len(text) > 20_000:
            lists = [(k, v) for k, v in trimmed.items()
                     if isinstance(v, list) and len(v) > 1]
            if not lists:
                break
            k, v = max(lists, key=lambda kv: len(json.dumps(kv[1], default=str)))
            trimmed[k] = v[:max(1, len(v) // 2)]
            trimmed['_truncated'] = True
            text = json.dumps(trimmed, default=str)
        return text if len(text) <= 20_000 else text[:20_000]
    return text[:20_000]


def build_server():
    import inspect

    from fastmcp import FastMCP

    # stateless_http/json_response are load-bearing (see __main__): without them
    # the server keeps per-session state in one instance's memory and drops
    # requests under multi-instance parallel load. run() forwards them as
    # **transport_kwargs into run_http_async, which declares them explicitly
    # (verified on fastmcp 3.4.12) — but run() would silently swallow them if a
    # fastmcp within the >=3.3,<4 pin stopped honoring them, reintroducing the
    # dropped-request bug with no error at boot. Guard it the same way
    # _build_auth guards its version-sensitive GoogleProvider kwargs: fail loud.
    _http = getattr(FastMCP, 'run_http_async', None)
    _params = set(inspect.signature(_http).parameters) if _http else set()
    if not {'stateless_http', 'json_response'} <= _params:
        raise RuntimeError(
            'installed fastmcp does not expose stateless_http/json_response on '
            'run_http_async; stateless transport cannot be guaranteed. Pin or '
            'upgrade fastmcp and re-verify (see docs/matcher-in-claude.md §4).'
        )

    gcs = _storage()
    embed_query = _make_embed_query()
    secret = _confirm_secret()
    mcp = FastMCP(name='matcher-mcp', auth=_build_auth())
    _prewarm_contact_index(gcs)

    _jobs_box: dict = {}
    _anth_box: dict = {}

    def _anthropic_client():
        """An Anthropic client for write_contact_messages, built once on first
        use — lazy like openai/fastmcp, so a missing key breaks only that tool."""
        if 'c' not in _anth_box:
            key = os.environ.get('ANTHROPIC_API_KEY', '')
            if not key:
                raise RuntimeError('ANTHROPIC_API_KEY is not set, so messages '
                                   'cannot be written')
            from anthropic import Anthropic
            _anth_box['c'] = Anthropic(api_key=key)
        return _anth_box['c']

    def _jobs_client():
        """A Cloud Run JobsClient (ADC), built once, only when a trigger fires —
        so the read-only Tier-1 tools and MCP_DEV never need Cloud Run creds."""
        if 'c' not in _jobs_box:
            from google.cloud import run_v2
            _jobs_box['c'] = run_v2.JobsClient()
        return _jobs_box['c']

    def run_tool(tool: str, impl, audit_args: dict):
        """Gate on a verified BW&CO actor, run `impl()`, audit, return a dict.
        An AccessDenied or any error is audited and returned as an error dict
        (never a stack trace to the model)."""
        try:
            actor = auth.require_actor(_current_claims)
        except auth.AccessDenied as e:
            au.record(gcs, email='', tool=tool, args=audit_args, outcome='denied')
            return {'error': str(e)}
        try:
            result = impl()
            au.record(gcs, email=actor.email, tool=tool, args=audit_args,
                      outcome='ok')
            return result
        except Exception as e:  # noqa: BLE001
            au.record(gcs, email=actor.email, tool=tool, args=audit_args,
                      outcome='error')
            return {'error': f'{type(e).__name__}: {e}'}

    # ── search ────────────────────────────────────────────────────────────────
    @mcp.tool()
    def search_grants(query: str, agency: str = '', open_only: bool = True,
                      include_procurement: bool = False, limit: int = 10) -> str:
        """Rank open grant topics against a typed technology description. Set
        `agency` to one folder code (e.g. 'DOD', 'HHS') to narrow, or leave empty
        to search every agency. With `open_only` (default), archived/inactive and
        provably-expired topics (past deadline, not rolling) are dropped. Commodity
        /supply buys, sources-sought, sole-source and notice-of-intent-to-award
        notices are dropped as non-fundable unless `include_procurement` is set.
        Each result carries a 0-1 relevance score, a `record_kind`
        (solicitation/procurement/award), a `status` (open/rolling/unknown), a blank
        `due_date` when none is published, and `also_listed_under` naming any other
        folders the same opportunity appears in (collapsed to one row)."""
        args = {'query': query, 'agency': agency, 'open_only': open_only,
                'include_procurement': include_procurement, 'limit': limit}
        r = run_tool('search_grants', lambda: t_search.search_grants(
            gcs, embed_query, query, agency=(agency or None),
            open_only=open_only, include_procurement=include_procurement,
            limit=limit), args)
        return _emit(r)

    @mcp.tool()
    def search_companies(query: str, pools: str = 'clients,prospects',
                         limit: int = 10) -> str:
        """Find a company by name and get its company_key. `pools` is a
        comma-separated subset of clients,prospects."""
        args = {'query': query, 'pools': pools, 'limit': limit}
        pl = [p.strip() for p in pools.split(',') if p.strip()]
        r = run_tool('search_companies', lambda: t_co.search_companies(
            gcs, query, pools=tuple(pl), limit=limit), args)
        return _emit(r)

    @mcp.tool()
    def get_company(company_key: str) -> str:
        """A company's summary, website, pool, Drive folder assignments and any
        intake record. `company_key` is 'Name||https://site'."""
        args = {'company_key': company_key}
        r = run_tool('get_company', lambda: t_co.get_company(gcs, company_key),
                     args)
        return _emit(r)

    @mcp.tool()
    def search_contacts(query: str, source: str = '', limit: int = 10,
                        cursor: str = '') -> str:
        """Semantically find companies in the contact store (all lead sources
        AND the clients/prospects pools) whose company summary best matches a
        natural-language `query` — e.g. 'autonomous underwater drones' or
        'mRNA thermostable vaccine manufacturing'. This ranks by embedding
        similarity, unlike search_companies which matches on the company NAME.
        Set `source` to one folder (e.g. 'apollo', 'clients') to narrow, or
        leave empty for all. Each result carries the company_key, the folder it
        was found in, `also_in` naming any other folders it appears in, a full
        company summary, and a 0-1 relevance score. Coverage is reported by
        folder name in `sources_searched` / `sources_no_embeddings` /
        `sources_incomplete`; if `complete` is false, say which folders were not
        finished. Scores are comparable only within one source.

        `limit` is the TOTAL number of top companies to return (max 500). When
        the whole set fits one response it comes back in `results`. For a larger
        export it is written to a CSV in the bucket (`saved_to`) and `results`
        holds the first page: `total` is the full count, and `next_cursor` (when
        present) is passed back with the SAME query to fetch the next page with
        no re-scan. TO BUILD AN EXCEL/SPREADSHEET: page through every row (call
        again with the returned `cursor` until it is null), collect the rows,
        then build the .xlsx — each row has the full summary. To write outreach
        messages for the results, see write_contact_messages (ask first)."""
        args = {'query': query, 'source': source, 'limit': limit,
                'cursor': cursor}
        r = run_tool('search_contacts', lambda: t_search.search_contacts(
            gcs, embed_query, query, source=(source or None), limit=limit,
            cursor=(cursor or None)), args)
        return _emit(r)

    @mcp.tool()
    def write_contact_messages(companies: str, custom_messages: str,
                               query: str = '', note: str = '') -> str:
        """Write custom outreach messages for companies found with
        search_contacts — one message per company per custom message, written
        from each company's FULL summary (not the truncated search snippet), its
        first contact's name when the source has one, the search `query`, and an
        optional `note` (an event, an opportunity, an offer) every message may
        reference.

        `companies` is a JSON array of {"company_key", "source"} objects copied
        exactly from search_contacts results (≤50). `custom_messages` is the same
        JSON array run_matching takes: {"name": "intro_line", "instructions":
        "...", "example": "...", "columns": [...], "word_limit": 60}; columns
        here are company_name, website, industry, company_summary, first_name,
        last_name, query, note (default company_name, company_summary, query,
        note). ≤5 messages and ≤100 messages total per call.

        After search_contacts returns results:
          1. If the person has not said whether they want messages written for
             these companies, ASK whether they would like a custom message.
          2. If yes, ASK what the message should say and for an example of the
             exact output they want (and any note/context to include).
          3. Write a DIFFERENT example yourself — same format, tone and length,
             about a different made-up company — show it, and ask them to confirm
             that is exactly the output they want. Revise until they confirm.
             Only then call this tool.
        Costs about $0.001 per message (Haiku), counted against the person's
        daily cap. Returns the messages per company plus `saved_to` (a CSV in the
        bucket); call again with just `not_written` companies if any remain."""
        args = {'companies': companies, 'custom_messages': custom_messages,
                'query': query, 'note': note}
        try:
            actor = auth.require_actor(_current_claims)
        except auth.AccessDenied as e:
            au.record(gcs, email='', tool='write_contact_messages', args=args,
                      outcome='denied')
            return _emit({'error': str(e)})
        try:
            client = _anthropic_client()
        except Exception as e:  # noqa: BLE001
            au.record(gcs, email=actor.email, tool='write_contact_messages',
                      args=args, outcome='error')
            return _emit({'error': f'server misconfigured: {e}'})
        try:
            r = t_cmsg.write_contact_messages(
                gcs, client, companies, custom_messages, query=query, note=note,
                email=actor.email)
            au.record(gcs, email=actor.email, tool='write_contact_messages',
                      args=args, outcome='error' if 'error' in r else 'ok',
                      cost_usd=float(r.get('cost_usd') or 0.0))
            return _emit(r)
        except Exception as e:  # noqa: BLE001
            au.record(gcs, email=actor.email, tool='write_contact_messages',
                      args=args, outcome='error')
            return _emit({'error': f'{type(e).__name__}: {e}'})

    @mcp.tool()
    def get_profile(company_key: str) -> str:
        """A company's multi-aspect capability profile: aspects, confirmed
        markets and unexplored markets."""
        args = {'company_key': company_key}
        r = run_tool('get_profile', lambda: t_search.get_profile(gcs, company_key),
                     args)
        return _emit(r)

    @mcp.tool()
    def search_resumes(query: str, limit: int = 10) -> str:
        """Rank individual résumés by expertise against a natural-language query."""
        args = {'query': query, 'limit': limit}
        r = run_tool('search_resumes', lambda: t_search.search_resumes(
            gcs, embed_query, query, limit=limit), args)
        return _emit(r)

    # ── runs ──────────────────────────────────────────────────────────────────
    @mcp.tool()
    def list_runs(job: str, limit: int = 10) -> str:
        """Recent runs of a job (run_id + state). `job` is e.g. 'drive-sync-job',
        'matching-job', 'deep-research-job'."""
        args = {'job': job, 'limit': limit}
        r = run_tool('list_runs', lambda: t_runs.list_runs(gcs, job, limit=limit),
                     args)
        return _emit(r)

    @mcp.tool()
    def get_run_status(job: str, run_id: str) -> str:
        """One run's status.json (counts, state, errors), trimmed to the result
        budget."""
        args = {'job': job, 'run_id': run_id}
        r = run_tool('get_run_status',
                     lambda: t_runs.get_run_status(gcs, job, run_id), args)
        return _emit(r)

    @mcp.tool()
    def get_match_results(run_id: str, company_key: str = '', good_only: bool = False,
                          limit: int = 25, cursor: str = '') -> str:
        """Page a matching run's result rows. Filter to one `company_key` or to
        AI-validated good matches. Pass the returned `next_cursor` to continue."""
        args = {'run_id': run_id, 'company_key': company_key,
                'good_only': good_only, 'limit': limit, 'cursor': cursor}
        r = run_tool('get_match_results', lambda: t_runs.get_match_results(
            gcs, run_id, company_key=(company_key or None), good_only=good_only,
            limit=limit, cursor=(cursor or None)), args)
        return _emit(r)

    @mcp.tool()
    def list_match_options() -> str:
        """The choices a bulk match needs: the available contact sources (company
        pools/lead folders — apollo, sba, clients, prospects…) and the grant
        agency folders (DOD, HHS, SAM-GOV…) that exist right now. Call this BEFORE
        run_matching so the options offered are real, not guessed. Prospects is
        listed but `default_selected` is false. Names only — no counts."""
        r = run_tool('list_match_options',
                     lambda: t_mo.list_match_options(gcs), {})
        return _emit(r)

    @mcp.tool()
    def whats_new() -> str:
        """A digest of what the scheduled pipeline produced (latest run of each
        scheduled job) plus the open attention-queue counts."""
        r = run_tool('whats_new', lambda: t_runs.whats_new(gcs), {})
        return _emit(r)

    # ── attention + onboarding ────────────────────────────────────────────────
    @mcp.tool()
    def list_attention(kind: str = '', status: str = 'open', limit: int = 50) -> str:
        """Open items in the attention queue (what a scheduled job could not
        resolve). Filter by `kind`; `status='all'` for every status."""
        args = {'kind': kind, 'status': status, 'limit': limit}
        r = run_tool('list_attention', lambda: t_att.list_attention(
            gcs, kind=(kind or None), status=status, limit=limit), args)
        return _emit(r)

    @mcp.tool()
    def list_onboarding_proposals(status: str = 'open', limit: int = 50) -> str:
        """The Drive onboarding agent's proposals (compact). `status='all'` for
        every status."""
        args = {'status': status, 'limit': limit}
        r = run_tool('list_onboarding_proposals',
                     lambda: t_ob.list_onboarding_proposals(
                         gcs, status=(None if status == 'all' else status),
                         limit=limit), args)
        return _emit(r)

    @mcp.tool()
    def get_onboarding_proposal(folder_id: str) -> str:
        """One onboarding proposal in full: decision, confidence, evidence,
        conflicts and the document include/exclude table."""
        args = {'folder_id': folder_id}
        r = run_tool('get_onboarding_proposal',
                     lambda: t_ob.get_onboarding_proposal(gcs, folder_id), args)
        return _emit(r)

    # ── Tier-2 triggers (two-step confirmation) ───────────────────────────────
    def run_trigger(tool: str, args: dict, confirm_token: str):
        """Shared wrapper for the five trigger tools. With no confirm_token it
        returns an estimate + a token (no side effect); with a confirm_token it
        verifies, enforces the caps + run lock, triggers the job and audits the
        committed estimate cost. Gating, audit and error-hiding mirror run_tool."""
        try:
            actor = auth.require_actor(_current_claims)
        except auth.AccessDenied as e:
            au.record(gcs, email='', tool=tool, args=args, outcome='denied')
            return _emit({'error': str(e)})
        if not secret:
            au.record(gcs, email=actor.email, tool=tool, args=args, outcome='error')
            return _emit({'error': 'server misconfigured: MCP_CONFIRM_SECRET is '
                                   'not set, so triggers are disabled'})
        try:
            if not confirm_token:
                res = t_trig.estimate(gcs, tool, args, actor.email, secret=secret)
                au.record(gcs, email=actor.email, tool=tool, args=args,
                          outcome='estimate')
            else:
                res = t_trig.trigger(gcs, tool, args, actor.email, confirm_token,
                                     secret=secret, jobs_client=_jobs_client())
                outcome = ('triggered' if res.get('triggered')
                           else 'already_running' if res.get('already_running')
                           else 'error' if 'error' in res else 'ok')
                au.record(gcs, email=actor.email, tool=tool, args=args,
                          outcome=outcome, cost_usd=float(res.get('est_cost_usd') or 0.0))
            return _emit(res)
        except Exception as e:  # noqa: BLE001
            au.record(gcs, email=actor.email, tool=tool, args=args, outcome='error')
            return _emit({'error': f'{type(e).__name__}: {e}'})

    @mcp.tool()
    def run_matching(agencies: str, sources: str, threshold: float = 0.82,
                     top_k: int = 5, ai_validation: bool = True,
                     prewrite_email: bool = False, include_procurement: bool = False,
                     date_column: str = '', date_from: str = '', date_to: str = '',
                     include_undated: bool = True, custom_messages: str = '',
                     confirm_token: str = '') -> str:
        """Start a bulk matching run (contacts × grant topics). `agencies` and
        `sources` are comma-separated (e.g. 'DOD,HHS' / 'apollo,sba'); get the real
        options from list_match_options first. Optional grant date filter: set
        `date_column` to 'due_date' or 'scraped_at' plus `date_from`/`date_to`
        (ISO YYYY-MM-DD; either side may be omitted for a one-sided range), and
        `include_undated` (default true) to keep rolling/undated grants.
        `include_procurement` (default false) opts supply/sources-sought notices
        back in.

        CUSTOM MESSAGES — `custom_messages` adds AI-written columns to every
        matched row (the Bulk Matching "custom prompts"). It is a JSON array of
        {"name": "intro_line", "instructions": "...", "example": "...",
        "columns": ["company_summary","grant_summary"], "word_limit": 60}.
        `name` is the lowercase output column; `example` is a sample of the exact
        output wanted (used as a format/tone reference, never copied); `columns`
        are the match-row fields the writer sees (default company_summary +
        grant_summary; others: companyName, firstName, lastName, title,
        topic_number, agency, due_date, funding_amount, ...). Setting it turns
        `prewrite_email` on. Before calling this tool:
          1. If the person has not said whether they want custom messages, ASK
             whether they'd like one written for each match.
          2. If yes, ASK what the message should say and for an example of the
             exact output they want (or the format to follow).
          3. Write a DIFFERENT example yourself — the same format, tone and
             length, applied to a different made-up company and grant — show it,
             and ask them to confirm that is exactly the output they want. Revise
             until they confirm. Only then include it in `custom_messages`.

        Call once WITHOUT confirm_token to get an estimate and a confirm_token
        (it echoes the custom messages back), then call again with the SAME
        arguments plus that confirm_token to start the run."""
        args = {'agencies': agencies, 'sources': sources, 'threshold': threshold,
                'top_k': top_k, 'ai_validation': ai_validation,
                'prewrite_email': prewrite_email,
                'include_procurement': include_procurement,
                'date_column': date_column, 'date_from': date_from,
                'date_to': date_to, 'include_undated': include_undated,
                'custom_messages': custom_messages}
        return run_trigger('run_matching', args, confirm_token)

    @mcp.tool()
    def build_profiles(company_keys: str, pool: str = 'clients', sources: str = '',
                       target_aspects: int = 4, assess_unexplored: bool = True,
                       confirm_token: str = '') -> str:
        """(Re)build multi-aspect capability profiles for companies (≤25 per call).
        `company_keys` is comma-separated 'Name||https://site' keys. `pool` is
        clients or prospects; `sources` optionally narrows the material. Two-step:
        call without confirm_token for the estimate, then with it to start."""
        args = {'company_keys': company_keys, 'pool': pool, 'sources': sources,
                'target_aspects': target_aspects, 'assess_unexplored': assess_unexplored}
        return run_trigger('build_profiles', args, confirm_token)

    @mcp.tool()
    def sync_drive(company_keys: str, full_resync: bool = False,
                   dry_run: bool = False, confirm_token: str = '') -> str:
        """Sync the Google Drive folders of specific clients (only companies that
        already have an assigned folder). `company_keys` is comma-separated.
        Two-step: estimate first, then confirm with the token."""
        args = {'company_keys': company_keys, 'full_resync': full_resync,
                'dry_run': dry_run}
        return run_trigger('sync_drive', args, confirm_token)

    @mcp.tool()
    def sync_fathom(company_keys: str, lookback_days: int = 90,
                    full_resync: bool = False, dry_run: bool = False,
                    confirm_token: str = '') -> str:
        """Ingest recent Fathom meetings for specific companies. `company_keys` is
        comma-separated; `lookback_days` bounds the window. Two-step: estimate
        first, then confirm with the token."""
        args = {'company_keys': company_keys, 'lookback_days': lookback_days,
                'full_resync': full_resync, 'dry_run': dry_run}
        return run_trigger('sync_fathom', args, confirm_token)

    @mcp.tool()
    def run_onboarding_agent(folder_ids: str, dry_run: bool = False,
                             confirm_token: str = '') -> str:
        """Run the Drive onboarding agent on unmatched folders (≤10 per call) to
        propose which company each belongs to. `folder_ids` is comma-separated
        Drive folder ids (from list_attention 'drive_unmatched_folder' items).
        Two-step: estimate first, then confirm with the token."""
        args = {'folder_ids': folder_ids, 'dry_run': dry_run}
        return run_trigger('run_onboarding_agent', args, confirm_token)

    return mcp


if __name__ == '__main__':
    server = build_server()
    # FastMCP 3.x takes host/port as run() kwargs (forwarded into
    # transport_kwargs); it does NOT read FASTMCP_HOST/PORT here, so Cloud Run
    # needs them passed explicitly — bind 0.0.0.0:$PORT, not the 127.0.0.1:8000
    # default (which fails the Cloud Run startup probe).
    #
    # stateless_http=True is load-bearing, not a tuning knob. In the default
    # (stateful) mode FastMCP mints an Mcp-Session-Id and holds that session's
    # state in ONE instance's memory; matcher-mcp runs >1 instance with no
    # session affinity and scales to zero, so a later request routed to the other
    # instance (or after an idle scaledown) gets a 404 "session not found" and
    # the search is dropped. That was the measured failure under parallel load (a
    # flood of ~0.1s 404s on POST /mcp, worse the more calls arrived at once).
    # Stateless removes the per-instance session entirely, so any instance can
    # serve any request — the canonical Cloud Run MCP pattern. Safe here because
    # every tool is a plain request/response function: nothing streams to the
    # client, reports progress, samples, or elicits. json_response=True returns
    # one JSON body instead of holding an SSE stream open per request (which would
    # otherwise occupy a concurrency slot and race the 300s request timeout).
    server.run(transport='streamable-http', host='0.0.0.0',
               port=int(os.environ.get('PORT', '8080')),
               stateless_http=True, json_response=True)

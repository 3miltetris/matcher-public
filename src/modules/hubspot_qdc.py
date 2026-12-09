"""
hubspot_qdc.py — resolve the HubSpot companies that have had a positive
"quality discovery call" (QDC) into standard-column rows for the prospects pool.

The QDC outcome lives on the **deal** property `quality_discovery_call_` (an
enumeration), so the qualifying entity is the company *associated to* a
qualifying deal. This module does three HubSpot reads — deal search → deal→company
associations (v4) → company batch read — and returns one row per distinct
company in the same standard columns the Contact Importer produces, newest
qualified deal first.

Streamlit-free and self-contained (plain `requests`, mirroring the transport in
src/modules/intake/hubspot_sync.py). Imported by jobs/contact_import_job.py's
`hubspot_qdc` input mode; the token comes from env HUBSPOT_API_KEY in the job.

Token scopes: crm.objects.deals.read + crm.objects.companies.read (association
reads ride on the object-read scopes).
"""

import os
import re
import time

import pandas as pd
import requests

API = 'https://api.hubapi.com'

# Some HubSpot name fields hold a pasted Excel HYPERLINK formula, e.g.
# =HYPERLINK("https://…", "SUPER POWERS MOBILITY INC"). The file-import path
# strips these in _apply_col_map; this mode bypasses it, so strip them here —
# companyName feeds company_key, so a formula must never reach it.
_HYPERLINK_RE = re.compile(
    r'=HYPERLINK\s*\(\s*"[^"]*"\s*,\s*"([^"]*)"\s*\)', re.IGNORECASE)


def _clean_text(val) -> str:
    text = str(val or '').strip()
    if text.lower() in ('nan', 'none'):
        return ''
    m = _HYPERLINK_RE.match(text)
    return (m.group(1) if m else text).strip()

QDC_PROPERTY = 'quality_discovery_call_'

# "Anything but no" that actually represents a discovery call that happened and
# a company worth pursuing. Deliberately excludes "No", "No Show/Cancelled"
# (the call did not happen) and blank/unassigned (never marked).
DEFAULT_QDC_VALUES = [
    'Yes',
    'Fit, Not Ready (Nurture)',
    'Possible Fit - New Opportunity',
]

# Standard contact columns the downstream pipeline expects (same set and
# spelling as jobs/contact_import_job._STANDARD_FIELDS). Company lists carry no
# contact-level data, so firstName/lastName/email are always blank.
_STANDARD_FIELDS = [
    'companyWebsite', 'companyName', 'state', 'segment',
    'firstName', 'lastName', 'email', 'phone',
]

_COMPANY_PROPS = ['name', 'domain', 'website', 'state', 'industry', 'phone']


class HubSpotQdcError(RuntimeError):
    pass


def _normalize_url(url) -> str:
    url = str(url or '').strip()
    if not url or url.lower() in ('nan', 'none'):
        return ''
    if not url.startswith(('http://', 'https://')):
        url = 'https://' + url
    return url


def _primary_company_id(to_list: list) -> str:
    """The PRIMARY company id out of a v4 association `to` list. HubSpot marks the
    primary with a HUBSPOT_DEFINED association type whose label is 'Primary'; the
    list order is not a reliable proxy. Falls back to the first entry when none is
    labelled primary (the common single-company case)."""
    for t in (to_list or []):
        for at in (t.get('associationTypes') or []):
            cat = str(at.get('associationCategory') or '').upper()
            lab = str(at.get('label') or '').lower()
            if cat == 'HUBSPOT_DEFINED' and 'primary' in lab:
                return str(t.get('toObjectId') or '')
    return str((to_list[0].get('toObjectId') if to_list else '') or '')


class HubSpotQdc:
    """Thin HubSpot CRM reader for the QDC → prospects flow."""

    def __init__(self, token: str | None = None, session=None):
        self.token = token or os.environ['HUBSPOT_API_KEY']
        self.http  = session or requests.Session()

    # ── transport (retry/backoff, mirrors intake.hubspot_sync.HubSpot) ───────

    def _req(self, method: str, path: str, retries: int = 4, **kw) -> dict:
        for attempt in range(retries + 1):
            r = self.http.request(
                method, API + path, timeout=60,
                headers={'Authorization': f'Bearer {self.token}',
                         'Content-Type': 'application/json'}, **kw)
            if r.status_code in (429, 500, 502, 503, 504) and attempt < retries:
                time.sleep(float(r.headers.get('Retry-After') or 2 ** attempt))
                continue
            if not r.ok:
                raise HubSpotQdcError(f'{method} {path} → {r.status_code}: {r.text[:300]}')
            return r.json() if r.content else {}
        raise HubSpotQdcError(f'{method} {path}: retries exhausted')

    # ── deals ────────────────────────────────────────────────────────────────

    def search_qdc_deals(self, values: list[str]) -> list[dict]:
        """Every deal whose QDC outcome is in `values`, as {id, hs_lastmodifieddate}.

        Paginates on paging.next.after. HubSpot's search API caps at 10,000
        total results; the positive-QDC set is well under that today (~2.3k).
        """
        deals: list[dict] = []
        after: str | None = None
        while True:
            body = {
                'filterGroups': [{'filters': [
                    {'propertyName': QDC_PROPERTY, 'operator': 'IN', 'values': values}]}],
                'properties': [QDC_PROPERTY, 'hs_lastmodifieddate'],
                'limit': 100,
            }
            if after:
                body['after'] = after
            res = self._req('POST', '/crm/v3/objects/deals/search', json=body)
            for d in res.get('results', []):
                props = d.get('properties') or {}
                deals.append({
                    'id': str(d['id']),
                    'hs_lastmodifieddate': str(props.get('hs_lastmodifieddate') or ''),
                })
            after = (res.get('paging') or {}).get('next', {}).get('after')
            if not after:
                break
        return deals

    # ── associations (v4) ────────────────────────────────────────────────────

    def deal_company_ids(self, deal_ids: list[str]) -> dict[str, str]:
        """Map each deal id → its PRIMARY associated company id (deals with no
        company association are omitted). Batched 100 per request. A deal with
        several associated companies (an end-customer plus the small business, a
        parent/subsidiary) has a HubSpot-defined *primary* among them, and the v4
        batch read's `to` order does not guarantee it is first — so pick the
        primary by association type, falling back to the first only when none is
        marked."""
        out: dict[str, str] = {}
        for i in range(0, len(deal_ids), 100):
            chunk = deal_ids[i:i + 100]
            res = self._req(
                'POST', '/crm/v4/associations/deals/companies/batch/read',
                json={'inputs': [{'id': did} for did in chunk]})
            for r in res.get('results', []):
                frm = str((r.get('from') or {}).get('id') or '')
                to  = r.get('to') or []
                if frm and to:
                    out[frm] = _primary_company_id(to)
        return {k: v for k, v in out.items() if v}

    # ── companies ─────────────────────────────────────────────────────────────

    def fetch_companies(self, company_ids: list[str]) -> dict[str, dict]:
        """Batch-read companies → {company_id: properties dict}. Batched 100."""
        out: dict[str, dict] = {}
        for i in range(0, len(company_ids), 100):
            chunk = company_ids[i:i + 100]
            res = self._req(
                'POST', '/crm/v3/objects/companies/batch/read',
                json={'inputs': [{'id': cid} for cid in chunk],
                      'properties': _COMPANY_PROPS})
            for r in res.get('results', []):
                out[str(r.get('id') or '')] = r.get('properties') or {}
        return out


def _empty_frame() -> pd.DataFrame:
    return pd.DataFrame({f: pd.Series(dtype='object') for f in _STANDARD_FIELDS})


def qualifying_company_rows(hs: HubSpotQdc, values: list[str] | None = None) -> pd.DataFrame:
    """Standard-column rows for every distinct company with a positive-QDC deal.

    One row per company (deduped across its deals), companies with no website
    dropped, ordered by the company's newest qualifying deal first (so a per-run
    cap takes the freshest prospects).
    """
    values = values or DEFAULT_QDC_VALUES

    deals = hs.search_qdc_deals(values)
    if not deals:
        return _empty_frame()

    lastmod  = {d['id']: d['hs_lastmodifieddate'] for d in deals}
    deal_map = hs.deal_company_ids([d['id'] for d in deals])
    if not deal_map:
        return _empty_frame()

    # company id → newest hs_lastmodifieddate among its qualifying deals.
    recency: dict[str, str] = {}
    for deal_id, company_id in deal_map.items():
        lm = lastmod.get(deal_id, '')
        if lm > recency.get(company_id, ''):
            recency[company_id] = lm

    company_ids = list(recency)
    props_by_id = hs.fetch_companies(company_ids)

    rows = []
    for company_id in company_ids:
        p = props_by_id.get(company_id)
        if not p:
            continue
        website = _normalize_url(p.get('domain') or p.get('website') or '')
        if not website:
            continue
        rows.append({
            'companyWebsite': website,
            'companyName':    _clean_text(p.get('name')),
            'state':          _clean_text(p.get('state')),
            'segment':        _clean_text(p.get('industry')),
            'firstName':      '',
            'lastName':       '',
            'email':          '',
            'phone':          _clean_text(p.get('phone')),
            '_recency':       recency[company_id],
        })

    if not rows:
        return _empty_frame()

    df = pd.DataFrame(rows)
    df = (df.sort_values('_recency', ascending=False, kind='stable')
            .drop(columns='_recency')
            .reset_index(drop=True))
    return df[_STANDARD_FIELDS]

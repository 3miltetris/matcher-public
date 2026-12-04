"""Unit tests for src/modules/hubspot_qdc.py — the deal→company→standard-rows
resolver, driven by a fake requests session (no network)."""

import json

import pytest

from src.modules import hubspot_qdc as hq


# ── fake HubSpot HTTP session ────────────────────────────────────────────────

class _Resp:
    def __init__(self, payload: dict):
        self._payload = payload
        self.status_code = 200
        self.ok = True
        self.content = b'{}'
        self.text = ''
        self.headers: dict = {}

    def json(self):
        return self._payload


# Deals across two pages; d4 has no company association, d5's company has no
# website (both must be dropped). c1 is won by two deals (newest = d3).
_DEALS_PAGE_1 = {
    'results': [
        {'id': 'd1', 'properties': {'hs_lastmodifieddate': '2026-03-01T00:00:00Z'}},
        {'id': 'd2', 'properties': {'hs_lastmodifieddate': '2026-01-01T00:00:00Z'}},
    ],
    'paging': {'next': {'after': 'CUR'}},
}
_DEALS_PAGE_2 = {
    'results': [
        {'id': 'd3', 'properties': {'hs_lastmodifieddate': '2026-05-01T00:00:00Z'}},
        {'id': 'd4', 'properties': {'hs_lastmodifieddate': '2026-02-01T00:00:00Z'}},
        {'id': 'd5', 'properties': {'hs_lastmodifieddate': '2026-04-01T00:00:00Z'}},
    ],
}
_ASSOC = {
    'results': [
        {'from': {'id': 'd1'}, 'to': [{'toObjectId': 'c1'}]},
        {'from': {'id': 'd2'}, 'to': [{'toObjectId': 'c2'}]},
        {'from': {'id': 'd3'}, 'to': [{'toObjectId': 'c1'}]},
        {'from': {'id': 'd4'}, 'to': []},                       # no company → skipped
        {'from': {'id': 'd5'}, 'to': [{'toObjectId': 'c3'}]},
    ],
}
_COMPANIES = {
    'results': [
        {'id': 'c1', 'properties': {'name': 'Acme Robotics', 'domain': 'acme.com',
                                    'website': 'https://acme.com', 'state': 'CA',
                                    'industry': 'Defense', 'phone': '555'}},
        {'id': 'c2', 'properties': {'name': '=HYPERLINK("https://x.com/p", "Beta Co")',  # formula → stripped
                                    'domain': '', 'website': 'beta.io',                 # website fallback
                                    'industry': 'Health'}},
        {'id': 'c3', 'properties': {'name': 'No Site LLC'}},                    # no domain/website → dropped
    ],
}


class FakeSession:
    def __init__(self):
        self.calls: list[dict] = []

    def request(self, method, url, timeout=None, headers=None, json=None, **kw):
        self.calls.append({'method': method, 'url': url, 'json': json})
        if url.endswith('/crm/v3/objects/deals/search'):
            return _Resp(_DEALS_PAGE_2 if (json or {}).get('after') else _DEALS_PAGE_1)
        if url.endswith('/crm/v4/associations/deals/companies/batch/read'):
            return _Resp(_ASSOC)
        if url.endswith('/crm/v3/objects/companies/batch/read'):
            return _Resp(_COMPANIES)
        raise AssertionError(f'unexpected call: {method} {url}')


@pytest.fixture
def hs():
    return hq.HubSpotQdc(token='t', session=FakeSession())


# ── deal search ───────────────────────────────────────────────────────────────

def test_search_sends_in_filter_and_follows_pagination(hs):
    deals = hs.search_qdc_deals(hq.DEFAULT_QDC_VALUES)
    assert [d['id'] for d in deals] == ['d1', 'd2', 'd3', 'd4', 'd5']

    searches = [c for c in hs.http.calls if c['url'].endswith('/deals/search')]
    assert len(searches) == 2                                   # two pages fetched
    flt = searches[0]['json']['filterGroups'][0]['filters'][0]
    assert flt['propertyName'] == hq.QDC_PROPERTY
    assert flt['operator'] == 'IN'
    assert flt['values'] == hq.DEFAULT_QDC_VALUES
    assert searches[1]['json']['after'] == 'CUR'               # second page used the cursor


# ── associations ──────────────────────────────────────────────────────────────

def test_deal_company_ids_maps_and_drops_unassociated(hs):
    m = hs.deal_company_ids(['d1', 'd2', 'd3', 'd4', 'd5'])
    assert m == {'d1': 'c1', 'd2': 'c2', 'd3': 'c1', 'd5': 'c3'}   # d4 (no company) omitted


# ── end-to-end resolution ─────────────────────────────────────────────────────

def test_qualifying_rows_dedup_order_and_drops(hs):
    df = hq.qualifying_company_rows(hs)

    assert list(df.columns) == hq._STANDARD_FIELDS
    # c3 (no website) and d4 (no company) excluded → just c1, c2.
    # c2's name was a pasted HYPERLINK formula → stripped to its display text.
    assert df['companyName'].tolist() == ['Acme Robotics', 'Beta Co']
    # Newest qualifying deal first: c1's newest is d3 (2026-05), c2's is d2 (2026-01).
    assert df.iloc[0]['companyWebsite'] == 'https://acme.com'
    # Website fallback + https:// normalization when domain is blank.
    assert df.iloc[1]['companyWebsite'] == 'https://beta.io'
    assert df.iloc[0]['segment'] == 'Defense'
    # Contact-level fields are always blank for a company-only source.
    assert (df['email'] == '').all() and (df['firstName'] == '').all()


def test_empty_when_no_deals():
    class NoDeals(FakeSession):
        def request(self, method, url, **kw):
            self.calls.append({'url': url})
            if url.endswith('/deals/search'):
                return _Resp({'results': []})
            raise AssertionError('should not call past deal search')

    hs = hq.HubSpotQdc(token='t', session=NoDeals())
    df = hq.qualifying_company_rows(hs)
    assert df.empty and list(df.columns) == hq._STANDARD_FIELDS


def test_http_error_raises(hs):
    class Boom(FakeSession):
        def request(self, method, url, **kw):
            r = _Resp({})
            r.status_code, r.ok, r.text = 403, False, 'forbidden'
            return r

    bad = hq.HubSpotQdc(token='t', session=Boom())
    with pytest.raises(hq.HubSpotQdcError):
        bad.search_qdc_deals(hq.DEFAULT_QDC_VALUES)

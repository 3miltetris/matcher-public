"""Unit tests for the transport-agnostic Tier-1 tool layer (Phase 5.1).

Everything runs against the in-memory GCS fake — no network, no Streamlit. The
MCP server (services/matcher_mcp) is a thin wrapper over these functions, so
testing them here tests the behaviour that matters.
"""

import json

import pandas as pd

from src.modules import attention as aq, onboarding as ob
from src.modules.tools import (
    _common as cm, attention as t_att, contact_index as t_ci, match_options as t_mo,
    onboarding as t_ob, runs as t_runs, search as t_search,
)
from tests.mcp.conftest import put_csv, put_json, put_parquet


# ── _common ───────────────────────────────────────────────────────────────────

def test_list_subfolders(storage):
    put_json(storage, 'data/all-contacts/apollo/a.parquet', {})
    put_json(storage, 'data/all-contacts/apollo/b.parquet', {})
    put_json(storage, 'data/all-contacts/clients/c.parquet', {})
    assert cm.list_subfolders(storage, 'data/all-contacts/',
                              bucket='cc-matcher-bucket-jeg-v1') == ['apollo', 'clients']


def test_cap_text_middle_out():
    out = cm.cap_text('x' * 1000, 100)
    assert len(out) <= 100 + 40 and out.startswith('x') and out.endswith('x')
    assert 'elided' in out


def test_cursor_roundtrip_and_garbage():
    assert cm.decode_cursor(cm.encode_cursor(42)) == 42
    assert cm.decode_cursor(None) == 0
    assert cm.decode_cursor('not-a-cursor') == 0


# ── match_options ───────────────────────────────────────────────────────────────

def test_list_match_options(storage):
    put_json(storage, 'data/all-contacts/apollo/a.parquet', {})
    put_json(storage, 'data/all-contacts/clients/c.parquet', {})
    put_json(storage, 'data/all-contacts/prospects/p.parquet', {})
    put_json(storage, 'data/all-topics/processed/DOD/t.parquet', {})
    put_json(storage, 'data/all-topics/processed/SAM-GOV/t.parquet', {})
    out = t_mo.list_match_options(storage)

    assert out['agencies'] == ['DOD', 'SAM-GOV']
    assert out['date_columns'] == ['due_date', 'scraped_at']
    by_name = {s['name']: s for s in out['contact_sources']}
    assert set(by_name) == {'apollo', 'clients', 'prospects'}
    assert by_name['clients']['kind'] == 'pool'
    assert by_name['apollo']['kind'] == 'lead_source'
    # prospects is available but off by default; mirrors the Bulk Matching view
    assert by_name['prospects']['default_selected'] is False
    assert by_name['apollo']['default_selected'] is True
    # names only — no row counts anywhere
    assert all('count' not in k for s in out['contact_sources'] for k in s)


# ── attention ─────────────────────────────────────────────────────────────────

def test_list_attention(storage):
    aq.enqueue(storage, [
        {'kind': 'drive_unmatched_folder', 'subject_key': 'f1',
         'subject_label': 'Acme_INTERNAL', 'detail': {'section': 'A-H'}},
        {'kind': 'fathom_unmatched_domain', 'subject_key': 'acme.com',
         'subject_label': 'acme.com'},
    ])
    out = t_att.list_attention(storage)
    assert out['total'] == 2 and out['returned'] == 2
    assert out['open_counts'] == {'drive_unmatched_folder': 1,
                                  'fathom_unmatched_domain': 1}
    item = next(i for i in out['items'] if i['kind'] == 'drive_unmatched_folder')
    assert item['detail'] == {'section': 'A-H'}

    only = t_att.list_attention(storage, kind='fathom_unmatched_domain')
    assert only['returned'] == 1 and only['items'][0]['subject_key'] == 'acme.com'


# ── onboarding ────────────────────────────────────────────────────────────────

def test_onboarding_proposals(storage):
    ob.save_proposal(storage, {
        'folder_id': 'fld1', 'folder_name': 'Beta Systems_INTERNAL',
        'decision': 'existing_client', 'confidence': 'high',
        'company_key': 'Beta Systems||https://beta.com', 'review_status': 'open',
        'evidence': [{'claim': 'letterhead says Beta Systems', 'source': 'file:1'}],
        'documents': [{'file_id': '1', 'name': 'capstmt.pdf', 'category': 'technical',
                       'include': True, 'reason': 'capability'}],
    })
    lst = t_ob.list_onboarding_proposals(storage)
    assert lst['total'] == 1
    card = lst['proposals'][0]
    assert card['decision'] == 'existing_client' and card['n_documents'] == 1

    full = t_ob.get_onboarding_proposal(storage, 'fld1')
    assert full['found'] and full['confidence'] == 'high'
    assert full['evidence'][0]['source'] == 'file:1'
    assert full['documents'][0]['include'] is True

    assert t_ob.get_onboarding_proposal(storage, 'missing')['found'] is False


# ── runs ──────────────────────────────────────────────────────────────────────

def test_list_and_get_run_status(storage):
    put_json(storage, 'drive-sync-jobs/drive_sync_2026-10-01/status.json',
             {'run_id': 'drive_sync_2026-10-01', 'state': 'complete',
              'clients_updated': 3})
    put_json(storage, 'drive-sync-jobs/drive_sync_2026-10-02/status.json',
             {'run_id': 'drive_sync_2026-10-02', 'state': 'running', 'mode': 'scheduled',
              'error': None})

    runs = t_runs.list_runs(storage, 'drive-sync-job', limit=5)
    # newest first
    assert [r['run_id'] for r in runs['runs']] == \
        ['drive_sync_2026-10-02', 'drive_sync_2026-10-01']
    assert runs['runs'][0]['state'] == 'running'

    st = t_runs.get_run_status(storage, 'drive-sync-job', 'drive_sync_2026-10-01')
    assert st['found'] and st['status']['clients_updated'] == 3

    assert t_runs.get_run_status(storage, 'drive-sync-job', 'nope')['found'] is False
    assert 'error' in t_runs.list_runs(storage, 'no-such-job')


def test_get_run_status_trims(storage):
    big_list = [{'x': i} for i in range(100)]
    put_json(storage, 'deep-research-jobs/dr_1/status.json',
             {'run_id': 'dr_1', 'state': 'complete', 'results': big_list,
              'error': 'x' * 5000})
    st = t_runs.get_run_status(storage, 'deep-research-job', 'dr_1')['status']
    assert len(st['results']) == 25 and st['results_total'] == 100
    assert len(st['error']) < 5000


def test_get_match_results_filter_and_paginate(storage):
    seg = pd.DataFrame([
        {'companyName': 'Acme', 'companyWebsite': 'https://acme.com',
         'topic_number': 'A1', 'title': 'Sensors', 'good_match': 'yes'},
        {'companyName': 'Acme', 'companyWebsite': 'https://acme.com',
         'topic_number': 'A2', 'title': 'Radar', 'good_match': 'no'},
        {'companyName': 'Beta', 'companyWebsite': 'https://beta.com',
         'topic_number': 'B1', 'title': 'Optics', 'good_match': 'yes'},
    ])
    put_csv(storage, 'matching-results/run1/segment_001.csv', seg)

    allrows = t_runs.get_match_results(storage, 'run1')
    assert allrows['found'] and allrows['total'] == 3

    acme = t_runs.get_match_results(storage, 'run1',
                                    company_key='Acme||https://acme.com')
    assert acme['total'] == 2

    good = t_runs.get_match_results(storage, 'run1', good_only=True)
    assert good['total'] == 2
    assert {r['topic_number'] for r in good['rows']} == {'A1', 'B1'}

    page1 = t_runs.get_match_results(storage, 'run1', limit=2)
    assert page1['returned'] == 2 and page1['next_cursor']
    page2 = t_runs.get_match_results(storage, 'run1', limit=2,
                                     cursor=page1['next_cursor'])
    assert page2['returned'] == 1 and page2['next_cursor'] is None

    assert t_runs.get_match_results(storage, 'ghost')['found'] is False


def test_get_match_results_includes_custom_message_columns(storage):
    seg = pd.DataFrame([{'companyName': 'Acme', 'companyWebsite': 'https://acme.com',
                         'topic_number': 'A1', 'ai_message': 'body',
                         'intro_line': 'Your sensors fit.', 'unrelated': 'x'}])
    put_csv(storage, 'matching-results/run2/segment_001.csv', seg)
    put_json(storage, 'job-configs/run2.json', {'email_config': {'custom_prompts': [
        {'output_column': 'intro_line', 'system': 's', 'columns': []}]}})
    (row,) = t_runs.get_match_results(storage, 'run2')['rows']
    assert row['intro_line'] == 'Your sensors fit.' and row['ai_message'] == 'body'
    assert 'unrelated' not in row


def test_whats_new(storage):
    put_json(storage, 'drive-sync-jobs/ds1/status.json',
             {'state': 'complete', 'clients_updated': 4, 'attention_written': 7})
    put_json(storage, 'fathom-jobs/f1/status.json',
             {'state': 'complete', 'meetings_ingested': 9})
    aq.enqueue(storage, [{'kind': 'drive_unmatched_folder', 'subject_key': 'x'}])

    out = t_runs.whats_new(storage)
    assert out['jobs']['drive-sync-job']['clients_updated'] == 4
    assert out['jobs']['fathom-sync-job']['meetings_ingested'] == 9
    assert out['jobs']['sam-gov-job']['latest_run'] is None
    assert out['needs_attention'] == {'drive_unmatched_folder': 1}


# ── search: embeddings ────────────────────────────────────────────────────────

def _fake_embedder(vec):
    return lambda _text: list(vec)


def test_search_grants(storage):
    topics = pd.DataFrame([
        {'topic_number': 'T1', 'title': 'Hyperspectral imaging', 'agency': 'ARMY',
         'broad_agency': 'DOD', 'grant_summary': 'imaging sensors', 'due_date': '2026-12-01',
         'embeddings': [1.0, 0.0, 0.0]},
        {'topic_number': 'T2', 'title': 'Battery chemistry', 'agency': 'ARMY',
         'broad_agency': 'DOD', 'grant_summary': 'energy storage', 'due_date': '',
         'embeddings': [0.0, 1.0, 0.0]},
    ])
    put_parquet(storage, 'data/all-topics/processed/DOD/t_2026.parquet', topics)

    out = t_search.search_grants(storage, _fake_embedder([0.9, 0.1, 0.0]),
                                 'imaging', open_only=False, limit=2)
    assert out['topics_searched'] == 2
    assert out['results'][0]['topic_number'] == 'T1'
    assert out['results'][0]['score'] > out['results'][1]['score']

    scoped = t_search.search_grants(storage, _fake_embedder([0, 1, 0]),
                                    'x', agency='DOD', open_only=False)
    assert scoped['results'][0]['topic_number'] == 'T2'


def test_search_grants_dedup_across_folders(storage):
    # Same opportunity (same topic_number) listed under three consortium folders.
    row = {'topic_number': 'MUSA-1', 'title': 'Biomanufacturing call',
           'grant_summary': 'cell therapy manufacturing', 'due_date': '',
           'is_rolling': True, 'embeddings': [1.0, 0.0, 0.0]}
    for folder, label in (('NIIMBL', 'NIIMBL'), ('AFFOA', 'AFFOA'),
                          ('NEXTFLEX', 'NextFlex')):
        put_parquet(storage, f'data/all-topics/processed/{folder}/t.parquet',
                    pd.DataFrame([{**row, 'agency': label}]))

    out = t_search.search_grants(storage, _fake_embedder([1.0, 0.0, 0.0]),
                                 'manufacturing', open_only=True, limit=10)
    assert len(out['results']) == 1                       # collapsed to one row
    r = out['results'][0]
    assert r['status'] == 'rolling'
    assert len(r['also_listed_under']) == 2               # the other two labels
    assert out['topics_searched'] == 3                    # all three were scored


def test_search_grants_open_only_drops_expired(storage):
    topics = pd.DataFrame([
        {'topic_number': 'OLD', 'title': 'Expired call', 'agency': 'ARMY',
         'grant_summary': 'x', 'due_date': '2001-01-01', 'is_rolling': False,
         'embeddings': [1.0, 0.0, 0.0]},
        {'topic_number': 'ROLL', 'title': 'Rolling call', 'agency': 'ARMY',
         'grant_summary': 'x', 'due_date': 'nan', 'is_rolling': True,
         'embeddings': [0.9, 0.1, 0.0]},
    ])
    put_parquet(storage, 'data/all-topics/processed/DOD/t.parquet', topics)

    out = t_search.search_grants(storage, _fake_embedder([1.0, 0.0, 0.0]),
                                 'call', open_only=True, limit=10)
    nums = [r['topic_number'] for r in out['results']]
    assert 'OLD' not in nums and 'ROLL' in nums
    roll = out['results'][0]
    assert roll['due_date'] == ''                         # 'nan' scrubbed
    assert roll['broad_agency'] == 'DOD'                  # folder-injected

    # open_only=False keeps the expired one.
    allout = t_search.search_grants(storage, _fake_embedder([1.0, 0.0, 0.0]),
                                    'call', open_only=False, limit=10)
    assert 'OLD' in [r['topic_number'] for r in allout['results']]


def test_search_grants_filters_procurement_and_surfaces_record_kind(storage):
    topics = pd.DataFrame([
        {'topic_number': 'RD', 'title': 'Radiopharmaceutical R&D',
         'agency': 'NIH', 'grant_summary': 'development of novel F-18 tracers',
         'due_date': '2030-01-01', 'embeddings': [1.0, 0.0, 0.0]},
        {'topic_number': 'BUY', 'title': '6505--Radiopharmaceuticals',
         'agency': 'VA', 'grant_summary': 'supply of radiopharmaceutical product',
         'due_date': '2030-01-01', 'embeddings': [0.98, 0.02, 0.0]},
    ])
    put_parquet(storage, 'data/all-topics/processed/HHS/t.parquet', topics)

    # Default: the supply buy is dropped even though it scores high on topical fit.
    out = t_search.search_grants(storage, _fake_embedder([1.0, 0.0, 0.0]),
                                 'radiopharmaceuticals', open_only=False, limit=10)
    nums = [r['topic_number'] for r in out['results']]
    assert nums == ['RD']
    assert out['results'][0]['record_kind'] == 'solicitation'

    # Opt in: the supply buy returns, tagged as procurement.
    inc = t_search.search_grants(storage, _fake_embedder([1.0, 0.0, 0.0]),
                                 'radiopharmaceuticals', open_only=False,
                                 include_procurement=True, limit=10)
    by_num = {r['topic_number']: r for r in inc['results']}
    assert by_num['BUY']['record_kind'] == 'procurement'


def test_search_grants_empty_agency_streams_all(storage):
    put_parquet(storage, 'data/all-topics/processed/DOD/a.parquet', pd.DataFrame([
        {'topic_number': 'A', 'title': 'alpha', 'agency': 'ARMY', 'grant_summary': 'x',
         'due_date': '2030-01-01', 'embeddings': [1.0, 0.0]}]))
    put_parquet(storage, 'data/all-topics/processed/HHS/b.parquet', pd.DataFrame([
        {'topic_number': 'B', 'title': 'beta', 'agency': 'NCI', 'grant_summary': 'y',
         'due_date': '2030-01-01', 'embeddings': [0.0, 1.0]}]))

    out = t_search.search_grants(storage, _fake_embedder([0.0, 1.0]),
                                 'anything', open_only=True, limit=10)
    assert out['topics_searched'] == 2
    assert {r['topic_number'] for r in out['results']} == {'A', 'B'}
    assert out['results'][0]['topic_number'] == 'B'       # best cosine first


def test_search_grants_matches_a_split_topics_best_line_item(storage):
    # An omnibus topic whose averaged BLOB is orthogonal to the query, but one of
    # whose line items matches — the split surfaces it and names the ask.
    from src.modules import topic_split as ts
    base = {'topic_number': 'OMNI', 'title': 'Omnibus', 'agency': 'NCATS',
            'broad_agency': 'HHS', 'grant_summary': 'bundled', 'due_date': '2030-01-01',
            'embeddings': [0.0, 0.0, 1.0]}                 # blob orthogonal to query
    base.update(ts.build_topic_line_item_fields(
        [{'label': 'Target ID platforms', 'text': 'identify targets', 'keywords': 'k'},
         {'label': 'Bioengineering', 'text': 'materials', 'keywords': 'k'}],
        [[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], ['Phase I ceiling']))
    plain = {'topic_number': 'PLAIN', 'title': 'Single', 'agency': 'NCATS',
             'broad_agency': 'HHS', 'grant_summary': 'one ask', 'due_date': '2030-01-01',
             'embeddings': [1.0, 0.0, 0.0]}
    put_parquet(storage, 'data/all-topics/processed/HHS/t.parquet',
                pd.DataFrame([base, plain]))

    out = t_search.search_grants(storage, _fake_embedder([1.0, 0.0, 0.0]),
                                 'target identification platforms', limit=10)
    by = {r['topic_number']: r for r in out['results']}
    assert round(by['OMNI']['score'], 3) == 1.0             # matched via line item A
    assert by['OMNI']['matched_line_item'] == 'Target ID platforms'
    assert by['OMNI']['n_line_items'] == 2
    # the un-split topic also matches, with no ask attribution
    assert by['PLAIN']['matched_line_item'] == ''
    assert by['PLAIN']['n_line_items'] == 0


def test_search_resumes(storage):
    res = pd.DataFrame([
        {'firstName': 'Ada', 'lastName': 'Lovelace', 'company': 'Acme',
         'email': 'ada@acme.com', 'expertise_summary': 'optics + sensors',
         'resume_url': 'u1', 'embeddings': [1.0, 0.0]},
        {'firstName': 'Bob', 'lastName': 'Smith', 'company': 'Beta',
         'email': 'bob@beta.com', 'expertise_summary': 'finance',
         'resume_url': 'u2', 'embeddings': [0.0, 1.0]},
    ])
    put_parquet(storage, 'data/resumes/r_2026.parquet', res)
    out = t_search.search_resumes(storage, _fake_embedder([1.0, 0.05]), 'optics')
    assert out['resumes_searched'] == 2
    assert out['results'][0]['name'] == 'Ada Lovelace'


def test_search_contacts(storage):
    # A lead-source folder (camelCase convention) and a pool (clients convention).
    put_parquet(storage, 'data/all-contacts/apollo/a.parquet', pd.DataFrame([
        {'companyName': 'Optica Labs', 'companyWebsite': 'https://optica.com',
         'company_summary': 'hyperspectral imaging sensors', 'segment': 'Optics',
         'embeddings': [1.0, 0.0]},
        {'companyName': 'Volt Cells', 'companyWebsite': 'https://volt.com',
         'company_summary': 'battery chemistry', 'segment': 'Energy',
         'embeddings': [0.0, 1.0]},
    ]))
    put_parquet(storage, 'data/all-contacts/clients/c.parquet', pd.DataFrame([
        {'company_name': 'Sensor Co', 'companyWebsite': 'https://sensor.com',
         'summary': 'imaging payloads', 'embeddings': [0.9, 0.1]},
    ]))

    out = t_search.search_contacts(storage, _fake_embedder([1.0, 0.0]),
                                   'imaging', limit=10)
    # Store size is deliberately NOT exposed (hidden until the feature is signed off).
    assert 'contacts_searched' not in out
    names = [r['company_name'] for r in out['results']]
    assert names[:2] == ['Optica Labs', 'Sensor Co']          # best cosine first
    top = out['results'][0]
    assert top['source'] == 'apollo'
    assert top['company_key'] == 'Optica Labs||https://optica.com'
    assert top['industry'] == 'Optics'                        # segment -> industry
    assert 'hyperspectral' in top['summary']                  # company_summary read
    # coverage is reported by folder NAME only (no counts), and the run completed.
    assert set(out['sources_searched']) == {'apollo', 'clients'}
    assert out['complete'] is True and out['sources_incomplete'] == []

    # `source` restricts to one folder.
    scoped = t_search.search_contacts(storage, _fake_embedder([1.0, 0.0]),
                                      'x', source='clients')
    assert [r['company_name'] for r in scoped['results']] == ['Sensor Co']
    assert scoped['sources_searched'] == ['clients']


def test_search_contacts_reports_sources_without_embeddings(storage):
    put_parquet(storage, 'data/all-contacts/clients/c.parquet', pd.DataFrame([
        {'company_name': 'Has Vec', 'companyWebsite': 'https://hasvec.com',
         'summary': 'x', 'embeddings': [1.0, 0.0]}]))
    # A raw lead folder with no embeddings column at all (not yet profiled).
    put_parquet(storage, 'data/all-contacts/linkedin_connections/l.parquet',
                pd.DataFrame([{'company_name': 'No Vec',
                               'companyWebsite': 'https://novec.com'}]))

    out = t_search.search_contacts(storage, _fake_embedder([1.0, 0.0]), 'x')
    assert out['sources_searched'] == ['clients']
    assert out['sources_no_embeddings'] == ['linkedin_connections']
    assert [r['company_name'] for r in out['results']] == ['Has Vec']


def test_search_contacts_dedups_www_variants(storage):
    # Same company, www vs non-www + trailing slash — must collapse to one row.
    put_parquet(storage, 'data/all-contacts/apollo/a.parquet', pd.DataFrame([
        {'companyName': 'Dual Inc', 'companyWebsite': 'https://dual.com',
         'company_summary': 'robotics', 'embeddings': [1.0, 0.0]}]))
    put_parquet(storage, 'data/all-contacts/clients/c.parquet', pd.DataFrame([
        {'company_name': 'Dual Inc', 'companyWebsite': 'https://www.dual.com/',
         'summary': 'robotics', 'embeddings': [1.0, 0.0]}]))

    out = t_search.search_contacts(storage, _fake_embedder([1.0, 0.0]),
                                   'robotics', limit=10)
    assert len(out['results']) == 1
    r = out['results'][0]
    assert sorted([r['source'], *r['also_in']]) == ['apollo', 'clients']
    # the returned key is one of the real stored keys (usable by get_company)
    assert r['company_key'] in ('Dual Inc||https://dual.com',
                                'Dual Inc||https://www.dual.com/')


def _apollo_rows():
    return pd.DataFrame([
        {'company_name': 'Optica Labs', 'companyWebsite': 'https://optica.com',
         'summary': 'imaging sensors', 'segment': 'Optics', 'embeddings': [1.0, 0.0]},
        # same company twice in one blob (contact rows) -> one index row
        {'company_name': 'Optica Labs', 'companyWebsite': 'https://optica.com',
         'summary': 'imaging sensors', 'segment': 'Optics', 'embeddings': [1.0, 0.0]},
        {'company_name': 'Volt Cells', 'companyWebsite': 'https://volt.com',
         'summary': 'battery chemistry', 'segment': 'Energy', 'embeddings': [0.0, 1.0]},
    ])


def test_contact_index_serves_covered_blobs_without_live_scan(storage, monkeypatch):
    put_parquet(storage, 'data/all-contacts/apollo/a.parquet', _apollo_rows())
    built = t_ci.build_source(storage, 'apollo')
    assert built['rows'] == 2                       # deduped per company within the blob

    def no_live(*a, **k):
        raise AssertionError('covered blob must be served from the index')
    monkeypatch.setattr(t_search, '_score_contacts_blob', no_live)

    out = t_search.search_contacts(storage, _fake_embedder([1.0, 0.0]), 'imaging')
    assert [r['company_name'] for r in out['results']][0] == 'Optica Labs'
    top = out['results'][0]
    assert top['company_key'] == 'Optica Labs||https://optica.com'
    assert top['industry'] == 'Optics' and top['score'] > 0.99
    assert out['sources_searched'] == ['apollo'] and out['complete'] is True


def test_contact_index_live_scans_blobs_imported_after_the_build(storage):
    put_parquet(storage, 'data/all-contacts/apollo/a.parquet', _apollo_rows())
    t_ci.build_source(storage, 'apollo')
    # A new import lands after the nightly build — it must still be searchable.
    put_parquet(storage, 'data/all-contacts/apollo/b.parquet', pd.DataFrame([
        {'company_name': 'New Co', 'companyWebsite': 'https://new.co',
         'summary': 'fresh import', 'embeddings': [0.0, 1.0]}]))

    out = t_search.search_contacts(storage, _fake_embedder([0.0, 1.0]), 'x')
    names = {r['company_name'] for r in out['results']}
    assert {'New Co', 'Volt Cells'} <= names
    assert out['complete'] is True


def test_contact_index_skips_unchanged_and_records_no_embeddings(storage):
    put_parquet(storage, 'data/all-contacts/apollo/a.parquet', _apollo_rows())
    put_parquet(storage, 'data/all-contacts/linkedin_connections/l.parquet',
                pd.DataFrame([{'company_name': 'No Vec',
                               'companyWebsite': 'https://novec.com'}]))
    assert t_ci.build_source(storage, 'apollo').get('build_id')
    assert t_ci.build_source(storage, 'apollo') == {'source': 'apollo',
                                                    'skipped': 'up to date'}
    t_ci.build_source(storage, 'linkedin_connections')

    out = t_search.search_contacts(storage, _fake_embedder([1.0, 0.0]), 'x')
    assert out['sources_no_embeddings'] == ['linkedin_connections']
    assert out['sources_searched'] == ['apollo']


def test_search_contacts_dedups_same_host_with_different_names(storage):
    # Real case: one firm, two folders, two spellings of its name, same site.
    put_parquet(storage, 'data/all-contacts/doe_teaming_partners/d.parquet', pd.DataFrame([
        {'company_name': 'ionX Technologies, Inc.',
         'companyWebsite': 'https://ionxtechnologies.com', 'summary': 'x',
         'embeddings': [1.0, 0.0]}]))
    put_parquet(storage, 'data/all-contacts/sam/s.parquet', pd.DataFrame([
        {'company_name': 'IONX TECHNOLOGIES INC',
         'companyWebsite': 'http://www.IonXTechnologies.com/about', 'summary': 'x',
         'embeddings': [0.9, 0.1]}]))

    out = t_search.search_contacts(storage, _fake_embedder([1.0, 0.0]), 'x')
    assert len(out['results']) == 1
    r = out['results'][0]
    assert r['source'] == 'doe_teaming_partners' and r['also_in'] == ['sam']


def test_search_contacts_also_in_covers_folders_outside_the_scope(storage):
    # sam ranks the company too low to surface, and the search is scoped to doe —
    # also_in must still name sam, from sam's full host list.
    put_parquet(storage, 'data/all-contacts/doe_teaming_partners/d.parquet', pd.DataFrame([
        {'company_name': 'Montana Critical Metals',
         'companyWebsite': 'https://montanacriticalmetals.com', 'summary': 'x',
         'embeddings': [1.0, 0.0]}]))
    put_parquet(storage, 'data/all-contacts/sec_raise/r.parquet', pd.DataFrame([
        {'company_name': 'Montana Critical Metals Inc',
         'companyWebsite': 'https://montanacriticalmetals.com/', 'summary': 'x',
         'embeddings': [0.0, 1.0]}]))
    for src in ('doe_teaming_partners', 'sec_raise'):
        t_ci.build_source(storage, src)

    out = t_search.search_contacts(storage, _fake_embedder([1.0, 0.0]), 'x',
                                   source='doe_teaming_partners')
    assert out['results'][0]['also_in'] == ['sec_raise']


def test_search_contacts_shared_hosts_never_merge_companies(storage):
    put_parquet(storage, 'data/all-contacts/apollo/a.parquet', pd.DataFrame([
        {'company_name': 'Alpha', 'companyWebsite': 'https://www.linkedin.com/company/alpha',
         'summary': 'x', 'embeddings': [1.0, 0.0]},
        {'company_name': 'Beta', 'companyWebsite': 'https://linkedin.com/company/beta',
         'summary': 'x', 'embeddings': [0.9, 0.1]}]))
    out = t_search.search_contacts(storage, _fake_embedder([1.0, 0.0]), 'x')
    assert {r['company_name'] for r in out['results']} == {'Alpha', 'Beta'}


def test_search_contacts_large_limit_pages_and_exports(storage):
    # 120 companies with FULL (~600-char) summaries — far more than fits one 20k
    # tool result, so the export + cursor path kicks in.
    rows = [{'company_name': f'Co {i}', 'companyWebsite': f'https://co{i}.com',
             'summary': 'lithium extraction ' * 60, 'embeddings': [1.0, i / 1000]}
            for i in range(120)]
    put_parquet(storage, 'data/all-contacts/apollo/a.parquet', pd.DataFrame(rows))
    emb = _fake_embedder([1.0, 0.0])

    out = t_search.search_contacts(storage, emb, 'x', limit=100)
    assert out['total'] == 100                               # top-100 of 120 kept
    assert 0 < out['returned'] < 100                         # first page is a subset
    assert out['next_cursor']                                # more pages to come
    assert out['saved_to'].startswith('contact-search-exports/')  # full CSV written
    assert len(json.dumps(out, default=str)) < 20_000        # page under _emit's cap
    # full summaries are preserved on the rows (not shrunk to a 120-char floor)
    assert all(len(r['summary']) >= 500 for r in out['results'])

    # A page call reads the exported CSV: it must NOT re-embed or re-scan, so a
    # raising embedder proves pagination is cost-free.
    def boom(_text):
        raise AssertionError('a cursor/page call must not re-embed or re-scan')

    seen = [r['company_key'] for r in out['results']]
    cursor, guard = out['next_cursor'], 0
    while cursor:
        guard += 1
        assert guard < 60                                    # no infinite loop
        pg = t_search.search_contacts(storage, boom, 'x', limit=100, cursor=cursor)
        assert pg['saved_to'] == out['saved_to'] and pg['total'] == 100
        assert len(json.dumps(pg, default=str)) < 20_000
        seen += [r['company_key'] for r in pg['results']]
        cursor = pg['next_cursor']

    assert len(seen) == 100 == len(set(seen))                # every row once, no dupes

    # A garbled cursor falls back to a fresh scan rather than erroring.
    recovered = t_search.search_contacts(storage, emb, 'x', limit=100,
                                         cursor='not-a-real-cursor')
    assert recovered['total'] == 100


def test_search_contacts_small_result_needs_no_export(storage):
    put_parquet(storage, 'data/all-contacts/apollo/a.parquet', pd.DataFrame([
        {'company_name': 'Solo', 'companyWebsite': 'https://solo.com',
         'summary': 'imaging', 'embeddings': [1.0, 0.0]}]))
    out = t_search.search_contacts(storage, _fake_embedder([1.0, 0.0]), 'x', limit=25)
    assert out['total'] == 1 and out['returned'] == 1
    assert out['next_cursor'] is None and out['saved_to'] == ''


def test_contact_index_rebuilds_an_older_format(storage):
    put_parquet(storage, 'data/all-contacts/apollo/a.parquet', _apollo_rows())
    t_ci.build_source(storage, 'apollo')
    # Simulate a manifest written by the previous (format-1) build.
    blob = storage.bucket('cc-matcher-bucket-jeg-v1').blob(
        'data/contact-index/apollo/manifest.json')
    m = json.loads(blob.download_as_bytes())
    m.pop('format')
    blob.upload_from_string(json.dumps(m))
    assert 'skipped' not in t_ci.build_source(storage, 'apollo')


def test_contact_index_concurrent_misses_download_once(storage, monkeypatch):
    import threading
    import time as _time
    from tests.gcs_fake import FakeBlob
    put_parquet(storage, 'data/all-contacts/apollo/a.parquet', _apollo_rows())
    t_ci.build_source(storage, 'apollo')

    calls = []
    real = FakeBlob.download_as_bytes

    def slow(self, *a, **k):
        if self.name.endswith('vectors.npy'):
            calls.append(self.name)
            _time.sleep(0.2)                 # widen the race window
        return real(self, *a, **k)
    monkeypatch.setattr(FakeBlob, 'download_as_bytes', slow)

    threads = [threading.Thread(target=t_ci.load_index, args=(storage, 'apollo'))
               for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(calls) == 1


def test_search_contacts_budget_returns_instead_of_waiting(storage):
    put_parquet(storage, 'data/all-contacts/apollo/a.parquet', _apollo_rows())
    out = t_search.search_contacts(storage, _fake_embedder([1.0, 0.0]), 'x',
                                   time_budget_s=0)
    assert out['complete'] is False
    assert out['sources_incomplete'] == ['apollo']


def test_get_profile(storage):
    prof = pd.DataFrame([{
        'company_key': 'Acme||https://acme.com', 'company_name': 'Acme',
        'companyWebsite': 'https://acme.com', 'profile_summary': 'robotics co',
        'aspects': json.dumps([{'label': 'Edge AI', 'kind': 'technology',
                                'text': 'onboard inference', 'keywords': ['ai', 'edge']}]),
        'markets': json.dumps([{'market': 'Defense', 'tier': 1,
                                'subtitle': 'ISR payloads'}]),
        'unexplored_markets': json.dumps([{'market': 'Maritime',
                                           'rationale': 'sensors transfer to hulls'}]),
    }])
    put_parquet(storage, 'data/client-profiles/profiles.parquet', prof)

    out = t_search.get_profile(storage, 'Acme||https://acme.com')
    assert out['found'] and out['pool'] == 'clients'
    assert out['aspects'][0]['label'] == 'Edge AI'
    assert out['markets'][0]['market'] == 'Defense'
    assert out['markets'][0]['tier'] == '1st'
    assert out['unexplored_markets'][0]['market'] == 'Maritime'

    assert t_search.get_profile(storage, 'ghost||x')['found'] is False

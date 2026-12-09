"""Unit tests for topic_split — the omnibus-topic line-item splitter (Phase 0).

No network: the module itself makes no Claude/OpenAI/GCS calls (splitting and
embedding happen in the backfill job), so everything here is pure-function and the
parquet round-trip uses in-memory bytes.
"""

import io
import json

import numpy as np
import pandas as pd

from src.modules import grant_utils as gu
from src.modules import topic_split as ts


# ── is_omnibus gate ──────────────────────────────────────────────────────────

def test_is_omnibus_short_single_ask_is_false():
    row = {'title': 'Widget calibration', 'grant_summary': 'Develop a better widget.'}
    assert ts.is_omnibus(row) is False


def test_is_omnibus_bulleted_long_text_is_true():
    # No omnibus token in the body — this isolates the bullet-count path.
    body = 'The program covers the following:\n' + '\n'.join(
        f'- A distinct fundable platform number {i} described at length ' + 'x' * 160
        for i in range(4)
    )
    assert len(body) >= ts._MIN_OMNIBUS_CHARS
    assert ts._bullet_count(body) >= ts._MIN_BULLETS
    assert ts.is_omnibus({'title': 'NCATS program', 'grant_summary': body}) is True


def test_is_omnibus_token_is_true():
    body = ('This omnibus solicitation supports research across the institute. '
            * 20)
    assert ts.is_omnibus({'title': 'SBIR', 'grant_summary': body}) is True


def test_is_omnibus_long_plain_text_without_signals_is_false():
    # Length alone is deliberately NOT an omnibus signal — a long single-ask topic
    # keeps its clean summary and burns no split call.
    assert ts.is_omnibus({'title': 't', 'grant_summary': 'word ' * 600}) is False
    # …but add an omnibus token and it qualifies.
    assert ts.is_omnibus({'title': 't',
                          'grant_summary': 'areas of interest: ' + 'word ' * 600}) is True


def test_is_omnibus_falls_back_to_description():
    row = {'title': 't', 'grant_summary': '',
           'description': 'areas of interest: ' + 'y' * 800}
    assert ts.is_omnibus(row) is True


# ── parse_split_response ─────────────────────────────────────────────────────

def _resp(line_items, requirements=None):
    obj = {'line_items': line_items}
    if requirements is not None:
        obj['requirements'] = requirements
    return json.dumps(obj)


def test_parse_basic():
    raw = _resp(
        [{'label': 'Target ID platforms', 'text': 'Platforms that identify targets.',
          'keywords': 'target, discovery'},
         {'label': 'Analytical characterization', 'text': 'Mass spec and biophysics.',
          'keywords': 'mass spec'}],
        ['Phase I ceiling $314,363', 'No clinical trials under this notice'],
    )
    out = ts.parse_split_response(raw)
    assert len(out['line_items']) == 2
    assert out['line_items'][0]['label'] == 'Target ID platforms'
    assert out['requirements'] == ['Phase I ceiling $314,363',
                                   'No clinical trials under this notice']


def test_parse_tolerates_code_fences():
    raw = '```json\n' + _resp([{'label': 'A', 'text': 'does a thing'}]) + '\n```'
    out = ts.parse_split_response(raw)
    assert out['line_items'][0]['label'] == 'A'


def test_parse_drops_incomplete_and_dedups_by_label():
    raw = _resp([
        {'label': 'Keep', 'text': 'real ask'},
        {'label': 'NoText', 'text': ''},               # dropped: no text
        {'label': '', 'text': 'no label'},             # dropped: no label
        {'label': 'keep', 'text': 'dup label diff case'},  # dropped: dup
    ])
    out = ts.parse_split_response(raw)
    assert [li['label'] for li in out['line_items']] == ['Keep']


def test_parse_requirements_string_coerced_to_list():
    raw = _resp([{'label': 'A', 'text': 'x'}], requirements='only one req')
    assert ts.parse_split_response(raw)['requirements'] == ['only one req']


def test_parse_no_line_items_raises():
    import pytest
    with pytest.raises(ValueError):
        ts.parse_split_response(json.dumps({'requirements': ['r']}))
    with pytest.raises(ValueError):
        ts.parse_split_response(_resp([{'label': '', 'text': ''}]))


def test_parse_caps_at_max():
    many = [{'label': f'L{i}', 'text': f't{i}'} for i in range(ts.MAX_LINE_ITEMS + 5)]
    out = ts.parse_split_response(_resp(many))
    assert len(out['line_items']) == ts.MAX_LINE_ITEMS


# ── embed text ───────────────────────────────────────────────────────────────

def test_line_item_embed_text():
    t = ts.line_item_embed_text(
        {'label': 'Target ID', 'text': 'identify targets', 'keywords': 'a, b'})
    assert 'Target ID' in t and 'identify targets' in t and 'Keywords: a, b' in t


def test_requirements_not_in_embed_text():
    # The split separates asks from requirements; a requirement string is never
    # part of any line item's embed text.
    raw = _resp([{'label': 'Ask', 'text': 'a technical ask', 'keywords': 'k'}],
                ['Only US small businesses may apply'])
    out = ts.parse_split_response(raw)
    blob = ' '.join(ts.line_item_embed_text(li) for li in out['line_items'])
    assert 'small businesses' not in blob


# ── build_topic_line_item_fields + parquet round-trip ────────────────────────

def test_build_fields_and_parquet_round_trip():
    lis = [{'label': 'A', 'text': 'aa', 'keywords': 'k1'},
           {'label': 'B', 'text': 'bb', 'keywords': 'k2'},
           {'label': 'C', 'text': 'cc', 'keywords': 'k3'}]
    vecs = [[0.1, 0.2, 0.3, 0.4], [1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]]
    fields = ts.build_topic_line_item_fields(lis, vecs, ['req one'])
    assert fields['n_line_items'] == 3
    assert fields['embedding_dim'] == 4
    assert fields['line_item_labels'] == 'A | B | C'
    assert json.loads(fields['requirements']) == ['req one']

    # Put the fields onto a topic row, round-trip through parquet, unpack.
    df = pd.DataFrame([{'topic_number': 'T1', 'title': 'x', **fields}])
    buf = io.BytesIO()
    df.to_parquet(buf)
    back = pd.read_parquet(io.BytesIO(buf.getvalue()))
    row = back.iloc[0]
    mat = ts.unpack_line_item_embeddings(row)
    assert mat.shape == (3, 4)
    np.testing.assert_allclose(mat, np.asarray(vecs, dtype=np.float32), rtol=1e-6)
    assert [li['label'] for li in ts.topic_line_items(row)] == ['A', 'B', 'C']
    assert ts.topic_requirements(row) == ['req one']


def test_build_fields_vector_mismatch_stores_nothing():
    lis = [{'label': 'A', 'text': 'aa'}, {'label': 'B', 'text': 'bb'}]
    fields = ts.build_topic_line_item_fields(lis, [[0.1, 0.2]])   # 2 items, 1 vec
    assert fields['n_line_items'] == 0
    assert fields['line_item_embeddings'] == []
    assert json.loads(fields['line_items']) == []


# ── backward compatibility ───────────────────────────────────────────────────

def test_unsplit_topic_unpacks_empty():
    # A topic row that was never split (the common case) yields an empty matrix,
    # so readers fall back to the single `embeddings` vector.
    row = {'topic_number': 'T', 'n_line_items': 0, 'line_item_embeddings': None}
    assert ts.unpack_line_item_embeddings(row).shape == (0, ts.EMBED_DIM)
    assert ts.topic_line_items(row) == []
    assert ts.topic_requirements(row) == []


def test_job_write_back_round_trip():
    """The backfill job's write-back: generation-guarded read_modify_write +
    apply_column_updates keyed by topic identity. Only the matched row gets line
    items; the other is untouched, and the list column round-trips through parquet."""
    import jobs.topic_split_job as job
    from src.modules import gcs_write as gw
    from tests.gcs_fake import FakeBlob

    store: dict = {}
    blob = FakeBlob(store, 'data/all-topics/processed/HHS/x.parquet')
    df = pd.DataFrame([
        {'topic_number': 'T1', 'title': 'Omnibus', 'grant_summary': 'a',
         'embeddings': [0.1, 0.2]},
        {'topic_number': 'T2', 'title': 'Single ask', 'grant_summary': 'b',
         'embeddings': [0.3, 0.4]},
    ])
    buf = io.BytesIO()
    df.to_parquet(buf, index=False)
    blob.upload_from_string(buf.getvalue())

    fields = ts.build_topic_line_item_fields(
        [{'label': 'Ask A', 'text': 'aa', 'keywords': 'k'},
         {'label': 'Ask B', 'text': 'bb', 'keywords': 'k'}],
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], ['a requirement'])
    updates = {'T1::omnibus': fields}

    gw.read_modify_write(
        blob,
        lambda d: gw.apply_column_updates(gu.ensure_line_item_columns(d), updates,
                                          job._key_mask))

    back = pd.read_parquet(io.BytesIO(blob.download_as_bytes()))
    r1 = back[back['topic_number'] == 'T1'].iloc[0]
    r2 = back[back['topic_number'] == 'T2'].iloc[0]
    assert int(r1['n_line_items']) == 2
    assert ts.unpack_line_item_embeddings(r1).shape == (2, 3)
    assert ts.topic_requirements(r1) == ['a requirement']
    # the single-ask row was never split
    assert int(r2['n_line_items'] or 0) == 0
    assert ts.unpack_line_item_embeddings(r2).shape[0] == 0
    # original single-vector embeddings survive on both rows
    assert list(r1['embeddings']) == [0.1, 0.2]


def test_ensure_line_item_columns_and_normalize_backfill():
    df = pd.DataFrame([{'topic_number': 'T', 'grant_summary': 'x',
                        'embeddings': [0.1, 0.2]}])
    out = gu.normalize_grant_columns(df)
    for col in gu.LINE_ITEM_DEFAULTS:
        assert col in out.columns
    assert out.iloc[0]['n_line_items'] == 0
    # empty frame is a no-op
    assert gu.ensure_line_item_columns(pd.DataFrame()).empty

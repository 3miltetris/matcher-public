"""Line-item topic matching in aspect_matching (Phase 2).

The point of the feature in one test: an omnibus topic whose averaged whole-topic
BLOB does not match a company, but one of whose distinct line-item asks does — so
the split surfaces a company the blurred vector hid, and attributes the winning ask.
"""

import numpy as np
import pandas as pd

from src.modules import aspect_matching as am
from src.modules import aspect_profile as ap
from src.modules import grant_utils as gu
from src.modules import topic_split as ts

DIM = ap.EMBED_DIM


def _vec(idx: int) -> list[float]:
    a = np.zeros(DIM, dtype=np.float64)
    a[idx] = 1.0
    return a.tolist()


def _profile(aspect_vec):
    """A one-aspect profile record whose single aspect embeds to `aspect_vec`."""
    return ap.build_profile_record(
        company_key='Acme||https://acme.com', company_name='Acme',
        website='https://acme.com', profile_summary='does  ask A',
        aspects=[{'label': 'Does A', 'kind': 'technology', 'text': 'does A',
                  'keywords': 'a', 'markets': []}],
        vectors=[aspect_vec], sources_used=[], fingerprint='', model='test')


def _topics():
    """Two topics:
      T1 omnibus — blob vector is _vec(5) (NO match to the company at _vec(0)),
        but split into line items A=_vec(0) (matches) and B=_vec(5).
      T2 un-split — single embedding _vec(0) (matches the company directly).
    """
    t1 = {'topic_number': 'T1', 'title': 'Omnibus', 'agency': 'NCATS',
          'broad_agency': 'HHS', 'grant_summary': 'bundled asks',
          'embeddings': _vec(5)}
    t1.update(ts.build_topic_line_item_fields(
        [{'label': 'Ask A', 'text': 'does A', 'keywords': 'a'},
         {'label': 'Ask B', 'text': 'does B', 'keywords': 'b'}],
        [_vec(0), _vec(5)], ['req']))
    t2 = {'topic_number': 'T2', 'title': 'Single', 'agency': 'NCATS',
          'broad_agency': 'HHS', 'grant_summary': 'one ask', 'embeddings': _vec(0)}
    return gu.normalize_grant_columns(pd.DataFrame([t1, t2]))


def test_line_item_split_surfaces_what_the_blob_hides_and_attributes_the_ask():
    prof = _profile(_vec(0))
    unit = am.Unit(prof, None, -1, '')
    df = _topics()

    mat, meta, group, labels, texts = am.stack_topic_line_items(df)
    # 3 vector rows (2 line items for T1 + 1 blob for T2), 2 topics
    assert mat.shape == (3, DIM)
    assert list(group) == [0, 0, 1]
    assert labels == ['Ask A', 'Ask B', '']          # T2's blob has no ask label

    cands, skipped = am.match_units(
        [unit], mat, meta, threshold=0.5, min_hits=1, top_k=5,
        topic_group=group, line_item_labels=labels, line_item_texts=texts)

    got = {(r['topic_number'], r['line_item_label']): round(r['aspect_score'], 3)
           for _, r in cands.iterrows()}
    # T1 surfaces via its line item A (cosine 1.0), attributed to "Ask A".
    assert ('T1', 'Ask A') in got and got[('T1', 'Ask A')] == 1.0
    # T2 (un-split) matches directly, no ask label.
    assert ('T2', '') in got and got[('T2', '')] == 1.0
    # T1 never surfaces on ask B (orthogonal to the company).
    assert ('T1', 'Ask B') not in got


def test_blob_path_hides_the_omnibus_match_backward_compat():
    # The pre-split path: match against the single blob vectors only. T1's blob is
    # _vec(5), orthogonal to the company, so T1 does NOT qualify — exactly the
    # failure the line-item split fixes. (topic_group=None = legacy behaviour.)
    prof = _profile(_vec(0))
    unit = am.Unit(prof, None, -1, '')
    df = _topics()

    mat, meta = am.stack_topic_embeddings(df)
    assert mat.shape == (2, DIM)                       # one blob vector per topic
    cands, _ = am.match_units([unit], mat, meta, threshold=0.5, min_hits=1, top_k=5)
    nums = set(cands['topic_number'])
    assert nums == {'T2'}                              # only the directly-matching one
    assert 'T1' not in nums
    # and legacy rows carry an empty line_item_label (column still present)
    assert all(v == '' for v in cands['line_item_label'])


def test_rerank_message_uses_the_matched_ask_not_the_omnibus_blob():
    row = {'client': 'Acme', 'title': 'Omnibus', 'agency': 'NCATS',
           'line_item_label': 'Ask A', '_line_item_text': 'Ask A: does A',
           'grant_summary': 'the whole bundled omnibus blurb',
           'aspect_label': 'Does A', '_aspect_text': 'does A',
           '_profile_summary': 'p', 'market_kind': am.ROW_CONFIRMED}
    msg = am.rerank_user_message(row)
    assert 'Specific ask within this topic: Ask A' in msg
    assert 'Ask A: does A' in msg
    assert 'bundled omnibus blurb' not in msg          # the blob is NOT fed in

    # Un-split topic falls back to the full summary.
    row2 = dict(row, line_item_label='', _line_item_text='')
    assert 'the whole bundled omnibus blurb' in am.rerank_user_message(row2)


def test_rerank_groups_split_by_line_item():
    # Same client/topic/aspect, two different asks → two groups (different re-rank
    # text). Un-split rows (blank ask) keep the old grouping.
    cands = pd.DataFrame([
        {'_company_key': 'k', 'broad_agency': 'HHS', 'agency': 'NCATS',
         'topic_number': 'T1', 'aspect_label': 'Does A', 'line_item_label': 'Ask A',
         'market_kind': am.ROW_CONFIRMED},
        {'_company_key': 'k', 'broad_agency': 'HHS', 'agency': 'NCATS',
         'topic_number': 'T1', 'aspect_label': 'Does A', 'line_item_label': 'Ask B',
         'market_kind': am.ROW_CONFIRMED},
    ])
    assert len(am.rerank_groups(cands)) == 2

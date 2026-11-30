"""
Topic Partitions
----------------
Group the grant-topic agency folders under data/all-topics/processed/ into
named, editable *partitions*, so experimental sources (Air Force email
solicitations, non-US grants, one-off batches) can be matched in isolation
without polluting the main pool.

This is a purely Streamlit-side convenience: the mapping lives in one JSON blob
(data/all-topics/partitions.json), nothing moves in GCS, and the matching job /
MCP never see it. Bulk Matching and Grant Search read the map to scope which
agencies a run offers; everything else is unchanged.

Open to any signed-in user — a partition is a logical grouping, not a
destructive action. Deleting a partition just reassigns its folders back to the
main pool; no topic data is ever removed.
"""

import hashlib

import pandas as pd
import streamlit as st

import src.modules.access_control as ac
import src.modules.ui_common as uc

# ── Page ───────────────────────────────────────────────────────────────────

st.title('🗂️ Topic Partitions')
st.caption(
    'Group the grant-topic folders into partitions so experimental sources can '
    'be matched on their own, without mixing into the main pool. This only '
    'changes what Bulk Matching and Grant Search offer — no files move and the '
    'matching job is unaffected.'
)

client = uc.get_storage_client()

all_agencies = uc.list_prefixes(client, uc.TOPICS_PREFIX)
if not all_agencies:
    st.warning('No grant-topic folders found under `processed/`.')
    st.stop()

if 'part_data' not in st.session_state:
    st.session_state.part_data = uc.load_partitions(client)

data = st.session_state.part_data


def _persist_structural(updated: dict) -> None:
    """Persist a create/rename/delete immediately — these are structural and the
    UI makes them look applied, so committing only on 'Save assignments' would let
    a deleted/renamed partition silently reappear on reload. Folder assignments
    stay batched under that button. On failure nothing is lost: the session copy
    is left as-is and the error surfaced."""
    try:
        uc.save_partitions(client, updated, ac.current_user_email())
        st.session_state.part_data = uc.load_partitions(client)
        st.rerun()
    except Exception as e:
        st.error(f'Failed to save partitions: {e}')


# ── Section 1 · Partitions ─────────────────────────────────────────────────

st.subheader('1 · Partitions')
st.caption(
    f'`{uc.MAIN_POOL}` is the default and always exists — any folder not placed '
    'in another partition lives here, and it is what a default match run uses.'
)

new_col, _ = st.columns([2, 2])
with new_col:
    new_name = st.text_input(
        'New partition name',
        placeholder='e.g. Experimental, Non-US, Air Force emails',
        key='part_new_name',
    )
    if st.button('➕ Add partition', key='part_add', disabled=not new_name.strip()):
        name = new_name.strip()
        if name in data['partitions']:
            st.warning(f'A partition named `{name}` already exists.')
        else:
            data['partitions'].append(name)
            _persist_structural(data)

# Rename / delete the non-default partitions.
extra = [p for p in data['partitions'] if p != uc.MAIN_POOL]
if extra:
    st.markdown('**Rename or delete**')
    for p in extra:
        n_folders = len(uc.agencies_in_partition(p, all_agencies, data))
        rn_col, do_col, del_col = st.columns([3, 1, 1])
        renamed = rn_col.text_input(
            p, value=p, key=f'part_rn_{p}', label_visibility='collapsed'
        )
        if do_col.button('Rename', key=f'part_rndo_{p}',
                         disabled=(not renamed.strip() or renamed.strip() == p)):
            target = renamed.strip()
            if target in data['partitions']:
                st.warning(f'A partition named `{target}` already exists.')
            else:
                data['partitions'] = [target if x == p else x
                                      for x in data['partitions']]
                data['assignments'] = {k: (target if v == p else v)
                                       for k, v in data['assignments'].items()}
                _persist_structural(data)
        if del_col.button(f'🗑 Delete', key=f'part_del_{p}',
                          help=f'{n_folders} folder(s) → {uc.MAIN_POOL}'):
            data['partitions'] = [x for x in data['partitions'] if x != p]
            data['assignments'] = {k: v for k, v in data['assignments'].items()
                                   if v != p}
            _persist_structural(data)

# ── Section 2 · Folder assignments ─────────────────────────────────────────

st.divider()
st.subheader('2 · Assign folders')
st.caption('Set each topic folder\'s partition, then **Save**.')

names = uc.partition_names(data)
editor_df = pd.DataFrame({
    'Folder':    all_agencies,
    'Partition': [uc.partition_of(a, data) for a in all_agencies],
})

# Key the editor on the current partition set, so creating/renaming/deleting a
# partition re-renders a fresh table rather than carrying a stale edit that points
# at an option no longer offered (SelectboxColumn rejects an out-of-options value).
_editor_key = 'part_editor_' + hashlib.md5('|'.join(names).encode()).hexdigest()[:8]

edited = st.data_editor(
    editor_df,
    key=_editor_key,
    hide_index=True,
    use_container_width=True,
    disabled=['Folder'],
    column_config={
        'Folder': st.column_config.TextColumn('Folder', width='medium'),
        'Partition': st.column_config.SelectboxColumn(
            'Partition', options=names, width='medium', required=True,
        ),
    },
)

# Live preview of the resulting grouping.
with st.expander('Preview grouping', expanded=False):
    preview = {n: [] for n in names}
    for _, row in edited.iterrows():
        preview.setdefault(row['Partition'], []).append(row['Folder'])
    for n in names:
        folders = preview.get(n, [])
        st.markdown(f"**{n}** ({len(folders)}) — "
                    f"{', '.join(f'`{f}`' for f in folders) or '_empty_'}")

if st.button('💾 Save assignments', type='primary', key='part_save'):
    assignments = {
        row['Folder']: row['Partition']
        for _, row in edited.iterrows()
        if row['Partition'] != uc.MAIN_POOL
    }
    data['assignments'] = assignments
    try:
        uc.save_partitions(client, data, ac.current_user_email())
        st.session_state.part_data = uc.load_partitions(client)
        st.success('Partitions saved.')
    except Exception as e:
        st.error(f'Failed to save partitions: {e}')

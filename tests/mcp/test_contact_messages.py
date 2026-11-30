"""write_contact_messages — material lookup, prompting, failure isolation, spend."""

import json
from types import SimpleNamespace

import pandas as pd
import pytest

from src.modules.tools import contact_index as ci, contact_messages as cmx
from src.modules.tools import triggers as tg
from tests.mcp.conftest import put_parquet

EMAIL = 'john@bwcoconsulting.com'
LONG = 'Optica builds hyperspectral imaging sensors for crop monitoring. ' * 20  # >600 chars
MSG = {'name': 'intro_line', 'instructions': 'One line on why they fit.',
       'example': 'Hi Sam, your lidar fits our autonomy event.',
       'columns': ['first_name', 'company_summary', 'query', 'note'], 'word_limit': 25}


class FakeAnthropic:
    """Records each call; returns a canned answer, or refuses for a marked company."""
    def __init__(self, refuse_for: str = ''):
        self.calls, self.refuse_for = [], refuse_for
        self.messages = self

    def create(self, **kw):
        self.calls.append(kw)
        user = kw['messages'][0]['content']
        usage = SimpleNamespace(input_tokens=1000, output_tokens=40)
        if self.refuse_for and self.refuse_for in user:
            return SimpleNamespace(content=[], stop_reason='refusal', usage=usage)
        return SimpleNamespace(content=[SimpleNamespace(type='text', text='Hello there.')],
                               stop_reason='end_turn', usage=usage)


def _seed(storage):
    put_parquet(storage, 'data/all-contacts/apollo/a.parquet', pd.DataFrame([
        {'companyName': 'Optica Labs', 'companyWebsite': 'https://optica.com',
         'company_summary': LONG, 'firstName': 'Priya', 'lastName': 'Rao',
         'segment': 'Optics', 'embeddings': [1.0, 0.0]},
        {'companyName': 'Volt Cells', 'companyWebsite': 'https://volt.com',
         'company_summary': 'battery chemistry', 'embeddings': [0.0, 1.0]},
    ]))


COMPANIES = [{'company_key': 'Optica Labs||https://optica.com', 'source': 'apollo'},
             {'company_key': 'Volt Cells||https://volt.com', 'source': 'apollo'}]


@pytest.mark.parametrize('indexed', [False, True])
def test_writes_from_full_summary_and_contact_name(storage, indexed):
    _seed(storage)
    if indexed:                      # the index path: meta says which blob to read
        ci.build_source(storage, 'apollo')
    client = FakeAnthropic()
    out = cmx.write_contact_messages(storage, client, json.dumps(COMPANIES),
                                     json.dumps([MSG]), query='crop sensing',
                                     note='Ag-tech demo day, Dec 4')
    assert out['complete'] and out['messages_written'] == 2
    assert [r['messages']['intro_line'] for r in out['rows']] == ['Hello there.'] * 2
    optica = next(c for c in client.calls if 'Priya' in c['messages'][0]['content'])
    text = optica['messages'][0]['content']
    assert LONG.strip() in text                    # full summary, not the 600-char cut
    assert 'crop sensing' in text and 'Ag-tech demo day' in text
    assert MSG['example'] in optica['system'] and '25 words' in optica['system']
    assert 'temperature' not in optica              # SDK pin rule
    # CSV record saved with every message
    csv = storage.bucket(cmx.BUCKET).blob(out['saved_to']).download_as_text()
    assert 'intro_line' in csv and 'Priya' in csv


def test_one_refusal_does_not_lose_the_rest(storage):
    _seed(storage)
    out = cmx.write_contact_messages(storage, FakeAnthropic(refuse_for='battery'),
                                     COMPANIES, [MSG])
    by = {r['company_name']: r for r in out['rows']}
    assert by['Optica Labs']['messages']['intro_line'] == 'Hello there.'
    assert by['Volt Cells']['messages']['intro_line'] == ''
    assert 'refusal' in by['Volt Cells']['errors']['intro_line']


def test_unknown_company_is_reported_not_invented(storage):
    _seed(storage)
    out = cmx.write_contact_messages(
        storage, FakeAnthropic(),
        COMPANIES + [{'company_key': 'Ghost||https://ghost.io', 'source': 'apollo'}], [MSG])
    assert [c['company_key'] for c in out['not_found']] == ['Ghost||https://ghost.io']
    assert not out['complete'] and out['messages_written'] == 2


def test_spend_is_recorded_and_capped(storage):
    _seed(storage)
    out = cmx.write_contact_messages(storage, FakeAnthropic(), COMPANIES, [MSG],
                                     email=EMAIL)
    assert out['cost_usd'] > 0
    assert tg.today_spend(storage, EMAIL) == pytest.approx(out['cost_usd'], abs=1e-4)
    tg.add_spend(storage, EMAIL, 100.0)              # now over the $25 default cap
    capped = cmx.write_contact_messages(storage, FakeAnthropic(), COMPANIES, [MSG],
                                        email=EMAIL)
    assert 'cap' in capped['error']


@pytest.mark.parametrize('companies,messages', [
    ('[]', [MSG]),                                            # no companies
    ([{'company_key': 'NoSource||https://x.io'}], [MSG]),     # source missing
    (COMPANIES, []),                                          # no message
    (COMPANIES, [{**MSG, 'columns': ['grant_summary']}]),     # not a contact column
    (COMPANIES, [{**MSG, 'name': 'company_key'}]),            # reserved output name
    ([{'company_key': f'C{i}||https://c{i}.io', 'source': 'apollo'} for i in range(30)],
     [{**MSG, 'name': f'm{j}'} for j in range(4)]),           # 120 > MAX_CALLS
])
def test_rejects_bad_input(storage, companies, messages):
    out = cmx.write_contact_messages(storage, FakeAnthropic(), companies, messages)
    assert 'error' in out

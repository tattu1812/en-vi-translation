"""Fast A1 contract checks; no optimizer or model training."""
from argparse import Namespace
import json

import pytest

from src.evaluation.ablation_a1 import dataset_info, provenance, score_details, sha, summaries
from src.data.dataloader import DATA_DIR, TOKENIZER_PATH


def test_dataset_and_tokenizer_manifest():
    data = dataset_info(DATA_DIR, TOKENIZER_PATH)
    assert len(data) == 7
    assert all(v['lf_sha256'] == v['expected_sha256'] for v in data.values())
    assert all(v['content_matches_lf'] for k,v in data.items() if k.startswith('processed/'))


def test_provenance_guard(tmp_path):
    cp = {'lstm': {'sha256': 'a'}, 'transformer': {'sha256': 'b'}}
    data = {'tokenizer': {'expected_sha256': 'c'}}
    assert provenance(Namespace(provenance='UNKNOWN', full=False, provenance_evidence=None), cp, data)['status'] == 'UNKNOWN'
    with pytest.raises(ValueError):
        provenance(Namespace(provenance='UNKNOWN', full=True, provenance_evidence=None), cp, data)
    with pytest.raises(ValueError):
        provenance(Namespace(provenance='MISMATCH', full=False, provenance_evidence=None), cp, data)
    path = tmp_path/'evidence.json'
    path.write_text(json.dumps({'source':'training manifest','statement':'test',
        'checkpoint_sha256':{'lstm':'a','transformer':'b'},'training_artifact_sha256':{'tokenizer':'WRONG'}}))
    with pytest.raises(ValueError):
        provenance(Namespace(provenance='HASH_VERIFIED', full=True, provenance_evidence=path), cp, data)


def test_bleu_length_statistics_and_file_hash(tmp_path):
    result = score_details(['one two three four'], ['one two three four'])
    assert result['hypothesis_length'] == result['reference_length'] == 4
    assert result['length_ratio'] == result['brevity_penalty'] == 1
    p=tmp_path/'p'; p.write_bytes(b'abc')
    assert sha(p) == 'ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad'


def test_resume_rejects_stale_results(tmp_path):
    result=tmp_path/'lstm_greedy'
    result.mkdir()
    (result/'complete.json').write_text(json.dumps({'manifest_hash':'different'}))
    with pytest.raises(ValueError, match='invalid existing result'):
        summaries(tmp_path, ['source'], ['reference'], 'current', 1)

"""Check both Kaggle bundle mount formats without contacting Kaggle or training."""
import ast
import hashlib
import json
import zipfile
from pathlib import Path, PurePosixPath

import pytest

NOTEBOOK = Path(__file__).resolve().parents[1] / 'notebooks/a1_ablation_kaggle.ipynb'


def section():
    notebook = json.loads(NOTEBOOK.read_text(encoding='utf8'))
    for cell in notebook['cells']:
        if cell['cell_type'] == 'code':
            assert cell['execution_count'] is None and not cell['outputs']
            ast.parse(''.join(cell['source']))
    assert 'CONFIRM_FULL_RUN = False' in ''.join(notebook['cells'][1]['source'])
    cell = ''.join(notebook['cells'][4]['source'])
    start = cell.index("bundle = INPUT / 'a1_source_bundle.zip'")
    end = cell.index("print('SOURCE FILE INTEGRITY: PASS')", start)
    return cell[start:end]


def run_segment(root, blobs, archive_hash):
    source_hashes = {name: hashlib.sha256(blob).hexdigest() for name, blob in blobs.items()}
    namespace = {'INPUT': root, 'Path': Path, 'PurePosixPath': PurePosixPath,
                 'zipfile': zipfile, 'hashlib': hashlib, 'SOURCE_FILE_HASHES': source_hashes,
                 'BUNDLE_SHA': archive_hash, 'file_sha': lambda p: hashlib.sha256(p.read_bytes()).hexdigest()}
    exec(section(), namespace)
    return namespace['source_blobs']


def test_original_zip_and_extracted_folder(tmp_path):
    blobs = {'src/evaluation/ablation_a1.py': b'a1', 'tests/test_ablation_a1.py': b'test'}
    archive = tmp_path / 'a1_source_bundle.zip'
    with zipfile.ZipFile(archive, 'w') as z:
        for name, blob in blobs.items():
            z.writestr(name, blob)
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    assert run_segment(tmp_path, blobs, digest) == blobs
    archive.unlink()
    for name, blob in blobs.items():
        path = tmp_path / 'a1_source_bundle' / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(blob)
    assert run_segment(tmp_path, blobs, digest) == blobs
    (tmp_path / 'a1_source_bundle' / 'extra').write_text('unexpected')
    with pytest.raises(AssertionError, match='Unexpected or missing'):
        run_segment(tmp_path, blobs, digest)


def test_zip_hash_mismatch_rejected(tmp_path):
    archive = tmp_path / 'a1_source_bundle.zip'
    with zipfile.ZipFile(archive, 'w') as z:
        z.writestr('src/evaluation/ablation_a1.py', b'wrong')
    with pytest.raises(AssertionError, match='Original ZIP hash mismatch'):
        run_segment(tmp_path, {'src/evaluation/ablation_a1.py': b'a1'}, '0' * 64)

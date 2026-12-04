import json
import os

import numpy as np

NOTEBOOK = os.path.join(os.path.dirname(__file__), '..', 'examples', 'quickstart.ipynb')


def test_quickstart_notebook_runs(monkeypatch, tmp_path):
    """Every code cell of the quickstart notebook runs, in order, and classifies its slide."""
    monkeypatch.setenv('MPLBACKEND', 'Agg')
    monkeypatch.chdir(tmp_path)
    with open(NOTEBOOK) as fh:
        text = fh.read()
    for local in ('/autofs', '/local_mount', '/home', '/tmp', 'dp003'):
        assert local not in text, f'the saved outputs show a local path ({local})'
    nb = json.loads(text)
    namespace = {}
    for cell in nb['cells']:
        if cell['cell_type'] == 'code':
            exec(compile(''.join(cell['source']), NOTEBOOK, 'exec'), namespace)
    p = namespace['probabilities']
    assert p.shape == (2,) and np.isclose(p.sum(), 1.0, atol=1e-5)
    assert len(namespace['tiles']) == 8

"""Regression tests for the refactor, independent of the Streamlit installation."""
import importlib
import json
import os
import sys
import types

import numpy as np
import pytest
from PIL import Image

from pathoseg_ui import jobs, data_sources


# Importing GUI modules should not accidentally start a Streamlit web server.
def test_four_ui_pages_import(monkeypatch):
    """Checks that importing one page does not accidentally require another page."""
    fake = types.ModuleType('streamlit')
    fake.cache_resource = lambda **kwargs: (lambda func: func)
    monkeypatch.setitem(sys.modules, 'streamlit', fake)
    for name in ('segmentation', 'fine_tuning', 'evaluation', 'batch_processing'):
        module = importlib.import_module('pathoseg_ui.pages.' + name)
        assert callable(module.render)


# Avoid a race where a very fast worker finishes before the queued status is written.
def test_job_status_is_initialized_before_worker(monkeypatch, tmp_path):
    folder = tmp_path / 'job'
    observations = []

    class FakeProcess:
        pid = 43210

    def fake_popen(command, **kwargs):
        observations.append(json.loads((folder / 'status.json').read_text())['state'])
        assert '--train-split' in command
        return FakeProcess()

    monkeypatch.setattr(jobs.subprocess, 'Popen', fake_popen)
    pid = jobs.launch_training(folder, tmp_path / 'data', tmp_path / 'before.pt',
                               epochs=1, batch=2, lr=1e-5)
    assert pid == 43210
    assert observations == ['queued']
    assert jobs.read_status(folder)['state'] == 'queued'
    assert jobs.worker_pid(folder) == 43210


# Maintain compatibility with training jobs from the previous monolithic GUI.
def test_old_job_pid_is_still_recognized(tmp_path):
    """A user may be continuing a training job started with the old app.py."""
    folder = tmp_path / 'old_job'
    folder.mkdir()
    (folder / 'status.json').write_text(json.dumps({'state': 'running', 'pid': os.getpid()}))
    assert jobs.worker_pid(folder) == os.getpid()


# Protect evaluation against exact duplicate images already used for training.
def test_uploaded_test_cannot_duplicate_local_train(monkeypatch, tmp_path):
    local = tmp_path / 'bcss_demo'
    train = local / 'train'
    test = tmp_path / 'uploaded' / 'test'
    for folder in (train, test):
        (folder / 'images').mkdir(parents=True)
        (folder / 'masks').mkdir(parents=True)
        Image.fromarray(np.zeros((16,16,3), dtype=np.uint8)).save(folder / 'images' / 'a.png')
        Image.fromarray(np.zeros((16,16), dtype=np.uint8)).save(folder / 'masks' / 'a.png')
    monkeypatch.setattr(data_sources, 'DEMO_ROOT', local)
    monkeypatch.setattr(data_sources, 'JOBS', tmp_path / 'jobs')
    (tmp_path / 'jobs').mkdir()
    with pytest.raises(ValueError, match='DATA LEAKAGE'):
        data_sources.check_test_overlap(test)

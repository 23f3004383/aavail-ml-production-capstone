"""
Test isolation helpers.

Every test points AAVAIL_MODEL_DIR, AAVAIL_LOG_DIR and AAVAIL_REPORT_DIR at a
fresh temporary directory, and trains/predicts in "test" mode (models saved
with the ``test`` prefix, logs written to ``test-*.log``). Production models
in models/ and production logs in logs/ are never read or written by tests.
"""

import os
import shutil
import tempfile

ENV_VARS = ("AAVAIL_MODEL_DIR", "AAVAIL_LOG_DIR", "AAVAIL_REPORT_DIR")


class IsolatedDirs:
    def __init__(self):
        self.root = None
        self._saved = {}

    def start(self):
        self.root = tempfile.mkdtemp(prefix="aavail-test-")
        for var in ENV_VARS:
            self._saved[var] = os.environ.get(var)
            os.environ[var] = os.path.join(self.root, var.split("_")[1].lower())
        return self.root

    def stop(self):
        for var, value in self._saved.items():
            if value is None:
                os.environ.pop(var, None)
            else:
                os.environ[var] = value
        shutil.rmtree(self.root, ignore_errors=True)


def production_snapshot():
    """File names + modification times of production models and logs."""
    from scripts.config import ROOT_DIR
    snap = {}
    for sub in ("models", "logs"):
        folder = os.path.join(ROOT_DIR, sub)
        if os.path.isdir(folder):
            for f in os.listdir(folder):
                snap[os.path.join(sub, f)] = os.path.getmtime(os.path.join(folder, f))
    return snap

#!/usr/bin/env python
"""
Run every unit test with one command:

    python tests/run_all_tests.py

Covers the API, the model, the logging and the monitoring. All tests run in
"test" mode against temporary model/log directories, so production models
and logs are never touched. Exits with a non-zero code if any test fails.
"""

import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

if __name__ == "__main__":
    suite = unittest.defaultTestLoader.discover(os.path.join(ROOT, "tests"), pattern="test_*.py",
                                                top_level_dir=ROOT)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    sys.exit(0 if result.wasSuccessful() else 1)

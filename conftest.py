"""Make the ``minitwin`` package importable in tests without installing it.

If you have run ``pip install -e .`` this does nothing useful, but it means the
tests also work straight from a fresh checkout.
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))

"""Make the tests exercise the checkout they live in (not another installed copy of rb3f)."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

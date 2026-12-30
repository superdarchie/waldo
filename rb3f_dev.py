"""Run the rb3f command line from THIS checkout:  python -I rb3f_dev.py <rb3f args...>"""
import os
import runpy
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.argv[0] = "rb3f"
runpy.run_module("rb3f", run_name="__main__", alter_sys=True)

#!/usr/bin/env python3
"""Compatibility entry point: full validation and M4 artifact generation.

Usage: python3 bench/plots.py [results_dir] [docs_dir]
Implementation is in analyze_m4.py; old raw CSVs are no longer sufficient.
"""
from analyze_m4 import main

if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        import sys
        print(f"ANALYSIS ABORTED: {exc}", file=sys.stderr)
        sys.exit(1)

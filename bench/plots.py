#!/usr/bin/env python3
"""Compatibility entry point: pełna walidacja i generacja artefaktów M4.

Użycie: python3 bench/plots.py [results_dir] [docs_dir]
Implementacja jest w analyze_m4.py; stare surowe CSV nie są już wystarczające.
"""
from analyze_m4 import main

if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        import sys
        print(f"ANALIZA PRZERWANA: {exc}", file=sys.stderr)
        sys.exit(1)

"""Gemeinsame Einrichtung: der Wurzelordner der Demo steht im Importpfad. Die Mini-Instanzen stehen in tests/helpers.py (kleine Netze mit exakten Abbiegeanteilen)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

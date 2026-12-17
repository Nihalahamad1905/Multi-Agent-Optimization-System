"""Wrapper: python .gemini/skills/evo-engine/scripts/cli.py list|describe|validate|analyze ..."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evomas.cli import main
main()

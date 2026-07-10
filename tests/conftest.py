import sys
from pathlib import Path

# Make the repository root importable regardless of pytest's invocation dir.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

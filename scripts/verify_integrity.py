"""Check all distributed split files and sealed-dye exclusions."""
from pathlib import Path
import sys
import json
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from orbitalsolv.integrity import verify_release

if __name__ == "__main__":
    print(json.dumps(verify_release(), indent=2))

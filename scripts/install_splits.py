"""Copy the actual experimental indices into a runtime data directory."""
from pathlib import Path
import argparse
import shutil
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from orbitalsolv.integrity import SPLITS, verify_release

def install(data_root):
    verify_release()
    target = Path(data_root) / "splits"
    target.mkdir(parents=True, exist_ok=True)
    for path in SPLITS.glob("B*.npz"):
        shutil.copy2(path, target / path.name)
    return target

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", default="data")
    args = parser.parse_args()
    print(install(args.data_root))

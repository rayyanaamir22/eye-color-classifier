"""Unpack the notebook's results zip into runs/.

    python colab/import_results.py ~/Downloads/eyecolor-results.zip

Existing files with the same path are overwritten; other runs are left alone.
"""

from __future__ import annotations

import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    runs = ROOT / "runs"
    with zipfile.ZipFile(sys.argv[1]) as z:
        names = [n for n in z.namelist() if not n.endswith("/")]
        for n in names:
            if Path(n).is_absolute() or ".." in Path(n).parts:
                raise SystemExit(f"refusing unsafe path in zip: {n}")
        z.extractall(runs)
    found = sorted({Path(n).parts[0] for n in names})
    print(f"extracted {len(names)} files into runs/: {', '.join(found)}")
    for r in found:
        if (runs / r / "eval.md").exists():
            print(f"  runs/{r}/eval.md")


if __name__ == "__main__":
    main()

"""Export notebooks/final_pipeline.ipynb to clean standalone HTML for quick reading or PDF printing."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main() -> None:
    nb = ROOT / "notebooks" / "final_pipeline.ipynb"
    if not nb.exists():
        raise FileNotFoundError(f"Notebook not found: {nb}. Run build_notebook.py --execute first.")
    subprocess.run(
        [sys.executable, "-m", "jupyter", "nbconvert", "--to", "html", str(nb)],
        check=True,
    )
    print(f"[export] wrote {nb.with_suffix('.html')}")


if __name__ == "__main__":
    main()

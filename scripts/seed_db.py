"""Build the sample database without installing the CLI: python scripts/seed_db.py [path]."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sqlagent.seed import seed_database  # noqa: E402

if __name__ == "__main__":
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("data/shop.db")
    try:
        counts = seed_database(target)
    except FileExistsError as e:
        sys.exit(str(e))
    for table, count in counts.items():
        print(f"{table:<12} {count:>6}")
    print(f"wrote {target}")

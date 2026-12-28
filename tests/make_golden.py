"""
Regenerate golden.json, only after an intended physics change.
"""

import json
from pathlib import Path

from tests.cases import GOLDEN_CASES, summarize

OUT = Path(__file__).parent / "golden" / "golden.json"


def main():
    golden = {name: summarize(build()) for name, build in GOLDEN_CASES.items()}
    OUT.write_text(json.dumps(golden, indent=1, sort_keys=True))
    print(f"wrote {len(golden)} cases to {OUT}")


if __name__ == "__main__":
    main()

"""Build the human review and audit the combined scores against the sampling frame."""

from pathlib import Path
import json

import combine
import verify_readers


def main():
    rows, summary = combine.compare()
    combine.export(rows, summary)
    receipt = verify_readers.check()
    dest = Path(__file__).resolve().parent / "results/verification"
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "readers.json").write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    print("Independent paired readback passed for", receipt["proportions_recounted"], "proportions")


if __name__ == "__main__":
    main()

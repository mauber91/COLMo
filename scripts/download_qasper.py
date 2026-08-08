"""Download and checksum the official QASPER development source release."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

from colmo.data.qasper import download_qasper_dev


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=Path(".cache/qasper"),
        help="Cache directory for the extracted official JSON file.",
    )
    args = parser.parse_args()
    source = download_qasper_dev(args.cache_dir)
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    print(f"QASPER source: {source}")
    print(f"SHA-256: {digest}")


if __name__ == "__main__":
    main()

"""Build the fixed English Wikipedia page-count score vector from six hourly archives."""

import argparse
import gzip
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SHA256 = "28645c083d4b5178120a76616b4d6a99474afa5838fee08fd009b5c97bb429ae"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"Use a new score file: {args.output}")
    manifest = json.loads((HERE / "raw_manifest.json").read_text())
    counts = Counter()
    for raw in manifest["files"]:
        source = args.raw_dir / raw["file"]
        if hashlib.sha256(source.read_bytes()).hexdigest() != raw["sha256"]:
            raise ValueError(f"Wrong source SHA-256: {source.name}")
        with gzip.open(source, "rt", encoding="utf-8", errors="replace") as f:
            for line in f:
                if not line.startswith("en "):
                    continue
                fields = line.rstrip().split(" ")
                if len(fields) < 4:
                    continue
                try:
                    n = int(fields[2])
                except ValueError:
                    continue
                if n > 0:
                    counts[fields[1]] += n
    extensions = (".gif", ".jpg", ".jpeg", ".png", ".css", ".js", ".ico", ".svg")
    # Insertion order is part of the data definition for fixed-seed simulation.
    valid = [
        n
        for name, n in counts.items()
        if n >= 50
        and not name.lower().endswith(extensions)
        and "http://" not in name.lower()
        and "https://" not in name.lower()
    ]
    assert len(valid) == 108875 and max(valid) == 4331618
    scores = np.asarray(valid, dtype="<f8")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("wb") as out:
        np.save(out, scores, allow_pickle=False)
    actual = hashlib.sha256(args.output.read_bytes()).hexdigest()
    if actual != SHA256:
        raise ValueError(f"Rebuilt score hash {actual} differs from {SHA256}")
    print(f"{len(valid)} scores; SHA-256 {actual}")


if __name__ == "__main__":
    main()

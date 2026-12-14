"""Export lightweight real run evidence for GitHub without datasets/weights."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir")
    parser.add_argument("output_dir")
    args = parser.parse_args()
    source, dest = Path(args.run_dir), Path(args.output_dir)
    if dest.exists() and any(dest.iterdir()):
        raise ValueError(f"Output directory is not empty: {dest}")
    dest.mkdir(parents=True, exist_ok=True)
    manifest = {}
    for path in sorted(source.rglob("*")):
        if not path.is_file() or path.suffix not in (".json", ".jsonl", ".csv", ".png", ".pdf", ".txt"):
            continue
        relative = path.relative_to(source)
        target = dest / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
        manifest[str(relative)] = hashlib.sha256(target.read_bytes()).hexdigest()
    (dest / "EVIDENCE_SHA256.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Exported {len(manifest)} evidence files to {dest}; weights remain in {source}")


if __name__ == "__main__":
    main()

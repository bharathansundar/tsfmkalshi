"""Download checksum-verified public checkpoints specified by the frozen source."""
from __future__ import annotations

import argparse
import ast
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import urllib.request


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def model_constants(source):
    names = {"CHRONOS_REV", "TAB_REV", "TAB_FILE", "SHA256"}
    values = {}
    tree = ast.parse((source / "marketstudy" / "foundations.py").read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id in names:
                    if target.id == "SHA256" and isinstance(node.value, ast.Dict):
                        values[target.id] = {
                            values[key.id] if isinstance(key, ast.Name) else ast.literal_eval(key): ast.literal_eval(value)
                            for key, value in zip(node.value.keys, node.value.values)
                        }
                    else:
                        values[target.id] = ast.literal_eval(node.value)
    if values.keys() != names:
        raise ValueError("Cannot read all checkpoint pins from the original foundations.py")
    return values


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=root)
    parser.add_argument("--weights", type=Path, default=root / ".cache" / "weights")
    args = parser.parse_args()
    source, weights = args.source.resolve(), args.weights.resolve()
    pins = model_constants(source)
    files = [
        ("amazon/chronos-2", pins["CHRONOS_REV"], "config.json", "chronos/config.json"),
        ("amazon/chronos-2", pins["CHRONOS_REV"], "model.safetensors", "chronos/model.safetensors"),
        ("Prior-Labs/TabPFN-v2-reg", pins["TAB_REV"], pins["TAB_FILE"], pins["TAB_FILE"]),
    ]
    records = []
    for repository, revision, filename, relative in files:
        target = weights / relative
        expected = pins["SHA256"][filename]
        target.parent.mkdir(parents=True, exist_ok=True)
        url = f"https://huggingface.co/{repository}/resolve/{revision}/{filename}"
        if not target.is_file() or sha256(target) != expected:
            print(f"Downloading pinned public checkpoint: {repository}/{filename}", flush=True)
            request = urllib.request.Request(url, headers={"User-Agent": "prediction-market-study-reproduction/1.0"})
            partial = target.with_suffix(target.suffix + ".part")
            with urllib.request.urlopen(request, timeout=120) as response, partial.open("wb") as output:
                while block := response.read(1024 * 1024):
                    output.write(block)
            if sha256(partial) != expected:
                raise ValueError(f"Downloaded checkpoint failed SHA256 verification: {filename}")
            partial.replace(target)
        records.append(dict(repository=repository, revision=revision, file=relative,
                            sha256=sha256(target), bytes=target.stat().st_size, public_url=url))
        print(f"Verified {relative}", flush=True)
    manifest = dict(verified_utc=datetime.now(timezone.utc).isoformat(), files=records)
    (weights / "checkpoint-provenance.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

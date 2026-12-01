"""Run the frozen Kalshi study against isolated category folders.

Only category, filesystem destinations and HTTP transport pacing change. One
shared, hash-verified marketstudy package supplies all analysis implementations.
"""
from __future__ import annotations

import argparse
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime, timezone
import hashlib
import importlib
import importlib.metadata
import json
import os
from pathlib import Path
import re
import sys
import time
import tomllib
import traceback

HERE = Path(__file__).resolve().parent
PACKAGES = ["numpy", "pandas", "scipy", "matplotlib", "PyMuPDF", "torch", "chronos-forecasting", "transformers", "huggingface-hub", "tabpfn", "tabpfn-time-series", "scikit-learn", "statsmodels"]


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, default=str) + "\n", encoding="utf-8")


class Tee:
    def __init__(self, terminal, log):
        self.terminal, self.log = terminal, log

    def write(self, value):
        self.terminal.write(value)
        self.log.write(value)
        self.log.flush()
        return len(value)

    def flush(self):
        self.terminal.flush()
        self.log.flush()

    def isatty(self):
        return False

    def __getattr__(self, name):
        return getattr(self.terminal, name)


def verify_source(source, lock):
    actual = {}
    for relative, expected in lock["source_sha256"].items():
        path = source / relative
        if not path.is_file():
            raise FileNotFoundError(f"Frozen source file is missing: {path}")
        # Git may check frozen UTF-8 source out as CRLF on Windows. The lock
        # records repository LF text, so compare that canonical representation.
        # Data, forecasts and checkpoint hashes remain byte-for-byte hashes.
        actual[relative] = hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        if actual[relative] != expected:
            raise ValueError(f"Frozen source changed: {relative}")
    actual_modules = {str(p.relative_to(source)).replace("\\", "/") for p in (source / "marketstudy").rglob("*.py")}
    expected_modules = {name for name in lock["source_sha256"] if name.startswith("marketstudy/")}
    if actual_modules != expected_modules:
        raise ValueError(f"Unexpected source modules: {sorted(actual_modules ^ expected_modules)}")
    return actual


def configure(source, root, category):
    template = (source / "study.toml").read_text(encoding="utf-8")
    base = tomllib.loads(template)
    root.mkdir(parents=True, exist_ok=True)
    config_path = root / "study.toml"
    if not config_path.exists():
        if not category:
            raise ValueError("Supply --category when creating a category folder")
        changed, count = re.subn(r'^category\s*=.*$', "category = " + json.dumps(category), template, count=1, flags=re.MULTILINE)
        if count != 1:
            raise ValueError("Original study.toml must contain one category setting")
        config_path.write_text(changed, encoding="utf-8")
    with config_path.open("rb") as stream:
        config = tomllib.load(stream)
    if category and config["category"] != category:
        raise ValueError("Existing category config differs from --category")
    differences = {key: {"original": base.get(key), "current": config.get(key)} for key in base.keys() | config.keys() if base.get(key) != config.get(key)}
    if set(differences) - {"category"}:
        raise ValueError(f"Exact replication permits only a category change; found {differences}")
    for name in ["data", "results", "figs", "slides", "logs"]:
        (root / name).mkdir(parents=True, exist_ok=True)
    return config, differences


def inject(source, root, config, deps):
    # User-supplied dependency paths are explicitly ordered, highest priority first.
    for path in reversed(deps):
        sys.path.insert(0, str(path.resolve()))
    sys.path.insert(0, str(source))
    os.environ.setdefault("MPLCONFIGDIR", str(root / ".cache" / "matplotlib"))
    os.environ.setdefault("TABPFN_DISABLE_TELEMETRY", "1")
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    os.environ.setdefault("MKL_NUM_THREADS", "2")
    study = importlib.import_module("marketstudy")
    if Path(study.__file__).resolve() != source / "marketstudy" / "__init__.py":
        raise RuntimeError("Imported marketstudy is not the requested shared source")
    study.ROOT = root
    study.CFG.clear()
    study.CFG.update(config)
    study.DATA, study.RESULTS, study.FIGS = (root / name for name in ("data", "results", "figs"))
    return study


def verify_gbc(path, config, lock):
    import torch
    actual = digest(path)
    if actual != lock["gbc"]["sha256"]:
        raise ValueError("GBC checkpoint differs from the original saved synthetic model")
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    metadata = {key: checkpoint[key] for key in ("steps", "origins", "seed", "simulations")}
    for key, value in metadata.items():
        if value != config[key]:
            raise ValueError(f"GBC checkpoint metadata disagrees with category config: {key}")
    return {"path": str(path), "sha256": actual, "metadata": metadata}


def run_stage(args, source, root, study, lock, info):
    if args.stage == "collect":
        from transport import AdaptiveTransport
        exchange = importlib.import_module("marketstudy.exchange")
        state = (args.transport_state or source / ".cache" / "kalshi-transport.sqlite3").resolve()
        limiter = AdaptiveTransport(state, exchange.urlopen)
        exchange.urlopen = limiter
        info["transport"] = {"state": str(state), "before": limiter.snapshot(), "initial_interval": 1.0, "fastest_interval": 0.5, "speedup_successes": 200, "maximum_interval": 10.0}
        try:
            if args.collect_part in ("all", "catalog"):
                exchange.catalog()
            if args.collect_part in ("all", "candles"):
                exchange.candles()
        finally:
            info["transport"]["after"] = limiter.snapshot()
    elif args.stage == "prepare":
        importlib.import_module("marketstudy.sample").prepare()
    elif args.stage == "forecast":
        foundations = importlib.import_module("marketstudy.foundations")
        gbc = importlib.import_module("marketstudy.gbc")
        foundations.WEIGHTS = (args.weights or source / ".cache" / "weights").resolve()
        gbc.MODEL = (args.gbc or source / "results" / "gbc.pt").resolve()
        required = {"Chronos-2": ["chronos/config.json", "chronos/model.safetensors"], "TabPFN-TS": [foundations.TAB_FILE]}.get(args.model, [])
        info["weights"] = []
        for relative in required:
            path = foundations.WEIGHTS / relative
            if not foundations.verified(path):
                raise ValueError(f"Missing or checksum-invalid pinned weight: {path}")
            info["weights"].append({"path": str(path), "sha256": foundations.SHA256[path.name]})
        if args.model == "GBC":
            info["gbc"] = verify_gbc(gbc.MODEL, study.CFG, lock)
        importlib.import_module("marketstudy.forecast").run(args.model)
    elif args.stage == "evaluate":
        importlib.import_module("marketstudy.evaluate").evaluate()
    elif args.stage == "figures":
        importlib.import_module("marketstudy.figures").render()


def main(argv=None):
    default_source = HERE.parent
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--source", type=Path, default=default_source, help="The unchanged shared prediction-markets-tsfm directory")
    parser.add_argument("--root", type=Path, help="Study directory; defaults to --source for the original Science and Technology study")
    parser.add_argument("--category", help="Exact exchange category; required only when initializing study.toml")
    parser.add_argument("--stage", choices=["collect", "prepare", "forecast", "evaluate", "figures"], required=True)
    parser.add_argument("--model", choices=["Brownian", "Chronos-2", "TabPFN-TS", "GBC"], help="Required for forecast")
    parser.add_argument("--collect-part", choices=["all", "catalog", "candles"], default="all", help="Resume collection from a cached catalogue if needed")
    parser.add_argument("--weights", type=Path, help="Shared verified foundation weights directory")
    parser.add_argument("--gbc", type=Path, help="Original shared results/gbc.pt checkpoint")
    parser.add_argument("--deps", type=Path, action="append", default=[], help="Optional import paths in precedence order; venv packages before audit packages")
    parser.add_argument("--transport-state", type=Path, help="Shared limiter SQLite file; defaults to source/.cache/kalshi-transport.sqlite3 for every category")
    parser.add_argument("--check-only", action="store_true", help="Verify source/config/path wiring, without executing the chosen stage")
    args = parser.parse_args(argv)
    if args.stage == "forecast" and not args.model:
        parser.error("--model is required for --stage forecast")
    source = args.source.resolve()
    root = args.root.resolve() if args.root else source
    package = source / "marketstudy"
    if root in source.parents or root == package or package in root.parents:
        parser.error("--root cannot contain the source directory or be inside marketstudy")
    lock = json.loads((HERE / "source-lock.json").read_text(encoding="utf-8"))
    source_hashes = verify_source(source, lock)
    config, differences = configure(source, root, args.category)
    study = inject(source, root, config, args.deps)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    label = f"{stamp}-{args.stage}" + (f"-{args.model}" if args.model else "")
    manifest = root / "logs" / f"{label}.json"
    started = time.perf_counter()
    info = {"source_commit": lock["source_commit"], "source": str(source), "root": str(root), "stage": args.stage,
            "model": args.model, "check_only": args.check_only, "category": config["category"], "config": config,
            "config_changes": differences, "config_sha256": digest(root / "study.toml"), "source_sha256": source_hashes,
            "source_hash_format": "UTF-8 source bytes with CRLF normalized to repository LF",
            "wrapper_sha256": {name: digest(HERE / name) for name in ["replicate.py", "transport.py", "source-lock.json"]},
            "started_utc": datetime.now(timezone.utc).isoformat(), "python": sys.version, "packages": {}}
    for package in PACKAGES:
        try:
            info["packages"][package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            info["packages"][package] = None
    write_json(manifest, info)
    with (root / "logs" / f"{label}.log").open("w", encoding="utf-8") as logfile, redirect_stdout(Tee(sys.stdout, logfile)), redirect_stderr(Tee(sys.stderr, logfile)):
        try:
            print(f"{config['category']}: {args.stage}; shared source {lock['source_commit']}", flush=True)
            if args.check_only:
                print("Source/config/path verification passed; analysis stage not executed.", flush=True)
                info["injected_paths"] = {name: str(getattr(study, name)) for name in ["ROOT", "DATA", "RESULTS", "FIGS"]}
            else:
                run_stage(args, source, root, study, lock, info)
            info["status"] = "complete"
        except BaseException as exc:
            info["status"] = "failed"
            info["error"] = f"{type(exc).__name__}: {exc}"
            traceback.print_exc()
            raise
        finally:
            info["elapsed_seconds"] = time.perf_counter() - started
            info["finished_utc"] = datetime.now(timezone.utc).isoformat()
            info["data_sha256"] = {p.name: digest(p) for p in (root / "data").glob("*") if p.is_file()}
            info["result_sha256"] = {p.name: digest(p) for p in (root / "results").glob("*") if p.is_file()}
            write_json(manifest, info)


if __name__ == "__main__":
    main()

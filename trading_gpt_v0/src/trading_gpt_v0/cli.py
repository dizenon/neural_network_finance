# Adapted from marketgpt/cli.py (error handling and config writing pattern).
"""Command-line interface: `tgpt <command>` (design §15.1)."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import yaml

from .constants import CONFIG_DIR, TGPTError


def _write_config(kind: str, name: str, data: dict) -> Path:
    path = Path(CONFIG_DIR) / kind / f"{name}.yaml"
    if path.exists():
        raise TGPTError(f"{path} already exists")
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as fh:
        yaml.safe_dump(data, fh, sort_keys=False)
    return path


# ------------------------------------------------------------------------------------------- data


def cmd_data_import(a):
    from .config import load_dataset_spec
    from .sources import get_source

    spec = load_dataset_spec(a.dataset)
    rep = get_source(spec.source).import_data(spec, force=a.force)
    print(f"imported {len(rep.ok)} symbols, {len(rep.failed)} failed")
    for sym, why in rep.failed.items():
        print(f"  failed {sym}: {why}")


def cmd_data_build(a):
    from .dataset import build_dataset

    build_dataset(a.dataset)


def cmd_data_info(a):
    from .dataset import load_dataset, summary

    print(summary(load_dataset(a.dataset)))


def cmd_new_dataset(a):
    from .config import dataset_spec_from_dict

    d = {"name": a.name, "source": a.source, "interval": a.interval}
    for key, val in (("csv_dir", a.csv_dir), ("universe", a.universe), ("csv_format", a.format),
                     ("data_tz", a.tz), ("raw_interval", a.raw_interval)):
        if val:
            d[key] = val
    d["split"] = {"train_end": a.train_end, "val_end": a.val_end}
    dataset_spec_from_dict(d, stem=a.name)
    print(f"wrote {_write_config('datasets', a.name, d)}")


def cmd_new_model(a):
    from .config import model_spec_from_dict

    refs = []
    for part in a.datasets.split(","):
        name, _, w = part.strip().partition(":")
        refs.append({"name": name, "weight": float(w) if w else 1.0})
    d = {"name": a.name, "datasets": refs, "architecture": a.preset, "shape": a.shape,
         "management": a.management}
    if a.do_nothing == "punished":
        d["training"] = {"do_nothing": "punished"}
    if a.init_from:
        d["init_from"] = a.init_from
    model_spec_from_dict(d, stem=a.name)
    print(f"wrote {_write_config('models', a.name, d)}")


# ------------------------------------------------------------------------------------------- models


def cmd_train(a):
    from .train import train_model

    train_model(a.model, resume=a.resume, overwrite=a.overwrite, final=a.final, iters=a.iters, device=a.device)


def cmd_evaluate(a):
    from .evaluate import evaluate_model

    out = evaluate_model(a.model, a.split, device=a.device)
    print(f"report written to {out / 'report.md'}")


def cmd_signal(a):
    from .signal import run_signal

    run_signal(a.model, a.csv, position=a.position, drop_last=a.drop_last, fmt=a.format, tz=a.tz,
               capital=a.capital, device=a.device)


def cmd_replay(a):
    from .signal import run_replay

    out = run_replay(a.model, a.csv, start=a.date_from, end=a.date_to, fmt=a.format, tz=a.tz, out=a.out,
                     device=a.device)
    print(f"replay written to {out}")


def cmd_compare(a):
    from .evaluate import compare_models

    print(compare_models([m.strip() for m in a.models.split(",")], a.split))


def cmd_models_list(a):
    from .registry import card_summary_row, list_models

    rows = [card_summary_row(c) for c in list_models()]
    if not rows:
        print("no trained models")
        return
    cols = list(rows[0].keys())
    widths = {c: max(len(c), *(len(_fmt(r[c])) for r in rows)) for c in cols}
    print("  ".join(c.ljust(widths[c]) for c in cols))
    for r in rows:
        print("  ".join(_fmt(r[c]).ljust(widths[c]) for c in cols))


def _fmt(v) -> str:
    if v is None:
        return "-"
    if isinstance(v, float):
        return f"{v:.4g}"
    return str(v)


def cmd_pipeline(a):
    from .config import load_dataset_spec, load_model_spec
    from .dataset import dataset_dir
    from .evaluate import evaluate_model
    from .sources import get_source
    from .sources.base import raw_dir
    from .train import train_model

    for name in [m.strip() for m in a.model.split(",")]:
        spec = load_model_spec(name)
        for ref in spec.datasets:
            ds = load_dataset_spec(ref.name)
            rd = raw_dir(ds)
            if not rd.exists() or not any(rd.glob("*.csv")):
                print(f"[pipeline] importing {ds.name}")
                get_source(ds.source).import_data(ds)
            if not (dataset_dir(ds.name) / "meta.json").exists():
                print(f"[pipeline] building {ds.name}")
                from .dataset import build_dataset

                build_dataset(ds.name)
        print(f"[pipeline] training {name}")
        train_model(name, overwrite=a.overwrite, device=a.device)
        for split in ("val", "test"):
            out = evaluate_model(name, split, device=a.device)
            print(f"[pipeline] {split} report: {out / 'report.md'}")
        if a.final:
            print(f"[pipeline] final retraining of {name}")
            train_model(name, final=True, overwrite=a.overwrite, device=a.device)


# ------------------------------------------------------------------------------------------- parser


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="tgpt", description="trading_gpt_v0: trading signals in the shape of "
                                "Rule-Set A (session, HTF bias, sweep, MSS, FVG, entry)")
    sub = p.add_subparsers(dest="command", required=True)

    data = sub.add_parser("data", help="import, build and inspect datasets")
    dsub = data.add_subparsers(dest="data_command", required=True)
    x = dsub.add_parser("import")
    x.add_argument("--dataset", required=True)
    x.add_argument("--force", action="store_true")
    x.set_defaults(func=cmd_data_import)
    x = dsub.add_parser("build")
    x.add_argument("--dataset", required=True)
    x.set_defaults(func=cmd_data_build)
    x = dsub.add_parser("info")
    x.add_argument("--dataset", required=True)
    x.set_defaults(func=cmd_data_info)

    x = sub.add_parser("new-dataset", help="write a dataset config")
    x.add_argument("--name", required=True)
    x.add_argument("--source", required=True)
    x.add_argument("--interval", default="5m")
    x.add_argument("--raw-interval", dest="raw_interval")
    x.add_argument("--csv-dir", dest="csv_dir")
    x.add_argument("--universe")
    x.add_argument("--format")
    x.add_argument("--tz")
    x.add_argument("--train-end", dest="train_end", required=True)
    x.add_argument("--val-end", dest="val_end", required=True)
    x.set_defaults(func=cmd_new_dataset)

    x = sub.add_parser("new-model", help="write a model config")
    x.add_argument("--name", required=True)
    x.add_argument("--datasets", required=True, help='e.g. "eurusd_5m:1,fx_majors_5m:0.5"')
    x.add_argument("--preset", required=True)
    x.add_argument("--shape", default="firm", choices=["firm", "flexible"])
    x.add_argument("--management", default="bracket", choices=["bar", "bracket", "mixed"])
    x.add_argument("--do-nothing", dest="do_nothing", default="free", choices=["free", "punished"],
                   help="punish days without a trade while the model learns (DESIGN_do_nothing)")
    x.add_argument("--init-from", dest="init_from")
    x.set_defaults(func=cmd_new_model)

    x = sub.add_parser("train", help="train a model (pre-train, warm start, PPO)")
    x.add_argument("--model", required=True)
    g = x.add_mutually_exclusive_group()
    g.add_argument("--resume", action="store_true")
    g.add_argument("--overwrite", action="store_true")
    x.add_argument("--final", action="store_true")
    x.add_argument("--iters", type=int)
    x.add_argument("--device")
    x.set_defaults(func=cmd_train)

    x = sub.add_parser("evaluate", help="backtest on validation or test years and write the report")
    x.add_argument("--model", required=True)
    x.add_argument("--split", default="test", choices=["val", "test"])
    x.add_argument("--device")
    x.set_defaults(func=cmd_evaluate)

    x = sub.add_parser("signal", help="the model's action for the latest closed bar")
    x.add_argument("--model", required=True)
    x.add_argument("--csv", required=True)
    x.add_argument("--position")
    x.add_argument("--drop-last", dest="drop_last", action="store_true")
    x.add_argument("--format")
    x.add_argument("--tz")
    x.add_argument("--capital", type=float)
    x.add_argument("--device")
    x.set_defaults(func=cmd_signal)

    x = sub.add_parser("replay", help="run a model over any candle file")
    x.add_argument("--model", required=True)
    x.add_argument("--csv", required=True)
    x.add_argument("--from", dest="date_from")
    x.add_argument("--to", dest="date_to")
    x.add_argument("--format")
    x.add_argument("--tz")
    x.add_argument("--out")
    x.add_argument("--device")
    x.set_defaults(func=cmd_replay)

    x = sub.add_parser("compare", help="side-by-side table of evaluated models")
    x.add_argument("--models", required=True)
    x.add_argument("--split", default="test", choices=["val", "test"])
    x.set_defaults(func=cmd_compare)

    models = sub.add_parser("models", help="list trained models")
    msub = models.add_subparsers(dest="models_command", required=True)
    x = msub.add_parser("list")
    x.set_defaults(func=cmd_models_list)

    x = sub.add_parser("pipeline", help="import -> build -> train -> evaluate val+test [-> final]")
    x.add_argument("--model", required=True, help="one model or a comma-separated list")
    x.add_argument("--final", action="store_true")
    x.add_argument("--overwrite", action="store_true")
    x.add_argument("--device")
    x.set_defaults(func=cmd_pipeline)
    return p


def main(argv=None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = build_parser().parse_args(argv)
    try:
        args.func(args)
    except TGPTError as e:
        print(f"error: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()

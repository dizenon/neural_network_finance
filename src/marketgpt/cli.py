"""Command-line interface: `marketgpt <command>` (§14)."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import yaml

from .config import PRESETS, dataset_spec_from_dict, load_dataset_spec, model_spec_from_dict
from .constants import CONFIG_DIR, MarketGPTError


def _write_config(kind: str, name: str, data: dict) -> Path:
    path = Path(CONFIG_DIR) / kind / f"{name}.yaml"
    if path.exists():
        raise MarketGPTError(f"{path} already exists")
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as fh:
        yaml.safe_dump(data, fh, sort_keys=False)
    return path


# ---------------------------------------------------------------------------------- commands


def cmd_data_download(a):
    from .sources import get_source

    spec = load_dataset_spec(a.dataset)
    report = get_source(spec.source).download(spec, force=a.force)
    print(f"downloaded {len(report.ok)} symbols, {len(report.failed)} failed")
    for sym, why in report.failed.items():
        print(f"  failed {sym}: {why}")


def cmd_data_build(a):
    from .dataset import build_dataset

    out = build_dataset(a.dataset)
    print(f"built {out}")


def cmd_data_info(a):
    from .dataset import load_dataset

    print(load_dataset(a.dataset).summary())


def cmd_new_dataset(a):
    d = {"name": a.name, "source": a.source, "interval": a.interval}
    for key in ("universe", "csv_dir", "calendar", "start"):
        val = getattr(a, key)
        if val is not None:
            d[key] = val
    d["split"] = {"train_end": a.train_end, "val_end": a.val_end}
    dataset_spec_from_dict(d, "new dataset")  # validate before writing
    print(f"wrote {_write_config('datasets', a.name, d)}")


def cmd_new_model(a):
    refs = []
    for part in a.datasets.split(","):
        name, _, weight = part.strip().partition(":")
        refs.append({"name": name, "weight": float(weight or 1.0)})
    d = {"name": a.name, "datasets": refs, "architecture": a.preset}
    if a.init_from:
        d["init_from"] = a.init_from
    model_spec_from_dict(d, "new model")
    print(f"wrote {_write_config('models', a.name, d)}")


def cmd_train(a):
    from .train import train_model

    name = train_model(a.model, resume=a.resume, overwrite=a.overwrite, final=a.final,
                       max_steps=a.max_steps, device=a.device)
    print(f"trained model {name} -> models/{name}/")


def cmd_evaluate(a):
    from .evaluate import evaluate_model

    out = evaluate_model(a.model, a.split, device=a.device)
    print(f"evaluation written to {out}")


def cmd_forecast(a):
    from .forecast import run_forecast

    run_forecast(a.model, symbol=a.symbol, csv=a.csv, horizon=a.horizon, n_paths=a.paths,
                 temperature=a.temperature, seed=a.seed, source=a.source, interval=a.interval,
                 asset_class=a.asset_class, out=a.out, device=a.device)


def cmd_models_list(a):
    from .registry import card_summary_row, list_models

    rows = [card_summary_row(c) for c in list_models()]
    if not rows:
        print("no trained models in models/")
        return
    cols = list(rows[0])

    def fmt(v):
        if isinstance(v, float):
            return f"{v:.4f}"
        return "" if v is None else str(v)

    table = [[fmt(r[c]) for c in cols] for r in rows]
    widths = [max(len(c), *(len(t[i]) for t in table)) for i, c in enumerate(cols)]
    print("  ".join(c.ljust(w) for c, w in zip(cols, widths)))
    for t in table:
        print("  ".join(v.ljust(w) for v, w in zip(t, widths)))


def cmd_pipeline(a):
    from .config import load_model_spec
    from .dataset import build_dataset, dataset_dir
    from .evaluate import evaluate_model
    from .sources import get_source
    from .sources.base import raw_dir
    from .train import train_model

    spec = load_model_spec(a.model)
    for ref in spec.datasets:
        ds_spec = load_dataset_spec(ref.name)
        rd = raw_dir(ds_spec)
        if not rd.exists() or not any(rd.glob("*.csv")):
            print(f"[pipeline] downloading {ref.name}")
            get_source(ds_spec.source).download(ds_spec)
        if not (dataset_dir(ref.name) / "meta.json").exists():
            print(f"[pipeline] building {ref.name}")
            build_dataset(ref.name)
    print(f"[pipeline] training {a.model}")
    train_model(a.model, overwrite=a.overwrite, device=a.device)
    for split in ("val", "test"):
        print(f"[pipeline] evaluating {a.model} on {split}")
        evaluate_model(a.model, split, device=a.device)
    if a.final:
        print(f"[pipeline] final retraining of {a.model} on all data")
        train_model(a.model, final=True, overwrite=a.overwrite, device=a.device)
    print("[pipeline] done")


# ---------------------------------------------------------------------------------- parser


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="marketgpt", description="A GPT-style model for price series")
    sub = p.add_subparsers(dest="command", required=True)

    data = sub.add_parser("data", help="download, build and inspect datasets")
    dsub = data.add_subparsers(dest="data_command", required=True)
    x = dsub.add_parser("download", help="download raw bars")
    x.add_argument("--dataset", required=True)
    x.add_argument("--force", action="store_true")
    x.set_defaults(func=cmd_data_download)
    x = dsub.add_parser("build", help="clean, tokenize and split a dataset")
    x.add_argument("--dataset", required=True)
    x.set_defaults(func=cmd_data_build)
    x = dsub.add_parser("info", help="print a dataset summary")
    x.add_argument("--dataset", required=True)
    x.set_defaults(func=cmd_data_info)

    x = sub.add_parser("new-dataset", help="write a dataset config")
    x.add_argument("--name", required=True)
    x.add_argument("--source", required=True)
    x.add_argument("--interval", required=True)
    x.add_argument("--universe")
    x.add_argument("--csv-dir", dest="csv_dir")
    x.add_argument("--calendar")
    x.add_argument("--start")
    x.add_argument("--train-end", dest="train_end", required=True)
    x.add_argument("--val-end", dest="val_end", required=True)
    x.set_defaults(func=cmd_new_dataset)

    x = sub.add_parser("new-model", help="write a model config")
    x.add_argument("--name", required=True)
    x.add_argument("--datasets", required=True, help='e.g. "us_stocks_daily:1.0,crypto_hourly:0.5"')
    x.add_argument("--preset", required=True, choices=list(PRESETS))
    x.add_argument("--init-from", dest="init_from")
    x.set_defaults(func=cmd_new_model)

    x = sub.add_parser("train", help="train a model")
    x.add_argument("--model", required=True)
    g = x.add_mutually_exclusive_group()
    g.add_argument("--resume", action="store_true")
    g.add_argument("--overwrite", action="store_true")
    x.add_argument("--final", action="store_true", help="retrain on all data as <model>-final")
    x.add_argument("--max-steps", dest="max_steps", type=int)
    x.add_argument("--device")
    x.set_defaults(func=cmd_train)

    x = sub.add_parser("evaluate", help="evaluate a trained model")
    x.add_argument("--model", required=True)
    x.add_argument("--split", default="test", choices=["val", "test"])
    x.add_argument("--device")
    x.set_defaults(func=cmd_evaluate)

    x = sub.add_parser("forecast", help="forecast future prices")
    x.add_argument("--model", required=True)
    src = x.add_mutually_exclusive_group(required=True)
    src.add_argument("--symbol")
    src.add_argument("--csv")
    x.add_argument("--horizon", type=int)
    x.add_argument("--paths", type=int, default=200)
    x.add_argument("--temperature", type=float, default=1.0)
    x.add_argument("--seed", type=int, default=0)
    x.add_argument("--source")
    x.add_argument("--interval")
    x.add_argument("--asset-class", dest="asset_class")
    x.add_argument("--out")
    x.add_argument("--device")
    x.set_defaults(func=cmd_forecast)

    models = sub.add_parser("models", help="list trained models")
    msub = models.add_subparsers(dest="models_command", required=True)
    x = msub.add_parser("list")
    x.set_defaults(func=cmd_models_list)

    x = sub.add_parser("pipeline", help="download -> build -> train -> evaluate [-> final]")
    x.add_argument("--model", required=True)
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
    except MarketGPTError as e:
        print(f"error: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()

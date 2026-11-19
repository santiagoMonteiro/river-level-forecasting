"""Linha de comando: madeira <comando> [opções].

Exemplos:
  madeira prepare-data
  madeira run --config configs/v2.toml --model lstm
  madeira evaluate --config configs/v2.toml
  madeira compare-legacy --config configs/v1.toml --model sarima
"""

from __future__ import annotations

import argparse
import sys

from .config import load_config


def prepare_data(args) -> None:
    from .data import missing_intervals, prepare_station
    from .io import write_csv, write_json

    cfg = load_config(args.config)
    cfg.processed_dir.mkdir(parents=True, exist_ok=True)
    reports = {}
    for station, code in cfg.stations.items():
        frame, report = prepare_station(code, str(cfg.data_start.date()), str(cfg.data_end.date()))
        report["gaps"] = [(str(a), str(b)) for a, b in missing_intervals(code, str(cfg.data_start.date()),
                                                                          str(cfg.data_end.date()))]
        write_csv(cfg.processed_dir / f"{station}.csv", frame)
        reports[station] = report
        print(f"{station}: {report['days']} dias; faltantes={report['originally_missing']}; "
              f"doadora={report['donor']}; interpolados={report['interpolated']}")
    write_json(cfg.processed_dir / "preparation_report.json", reports)


def run(args) -> None:
    from .runner import run_model

    cfg = load_config(args.config)
    for model in args.model:
        run_model(cfg, model, stations=args.station)


def evaluate(args) -> None:
    from .evaluation.pipeline import evaluate_experiment

    evaluate_experiment(load_config(args.config), models=args.model)


def compare_legacy(args) -> None:
    from .legacy import compare_with_legacy

    compare_with_legacy(load_config(args.config), args.model, args.legacy_dir)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(prog="madeira", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("prepare-data", help="Gera data/processed a partir dos arquivos da ANA")
    p.add_argument("--config", default="configs/v2.toml")
    p.set_defaults(func=prepare_data)

    p = sub.add_parser("run", help="Seleciona e avalia um ou mais modelos")
    p.add_argument("--config", required=True)
    p.add_argument("--model", required=True, nargs="+")
    p.add_argument("--station", nargs="+", default=None, help="Restringe estações (depuração)")
    p.set_defaults(func=run)

    p = sub.add_parser("evaluate", help="Métricas, testes estatísticos, tabelas e figuras")
    p.add_argument("--config", required=True)
    p.add_argument("--model", nargs="+", default=None)
    p.set_defaults(func=evaluate)

    p = sub.add_parser("compare-legacy", help="Compara previsões com o v1 original")
    p.add_argument("--config", default="configs/v1.toml")
    p.add_argument("--model", required=True, nargs="+")
    p.add_argument("--legacy-dir", default="results/legacy_v1")
    p.set_defaults(func=compare_legacy)

    args = parser.parse_args(argv)
    try:
        args.func(args)
    except (ValueError, FileNotFoundError, KeyError) as error:
        print(f"Erro: {error}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()

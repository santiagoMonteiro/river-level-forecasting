"""Figuras (PDF) e tabelas (LaTeX) do artigo a partir de results/{exp}/evaluation.

Tudo é derivado dos arquivos da avaliação e das previsões de teste; nada é
digitado à mão. Saídas em ``paper/figures`` e ``paper/tables`` e um resumo
numérico em ``paper/evidence.json`` usado na redação.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import ExperimentConfig
from ..io import PROJECT_DIR, write_json

ORDER = ["timesfm", "chronos", "moirai", "lstm", "sarima", "persistence", "seasonal_naive"]
FOUNDATION = ["timesfm", "chronos", "moirai"]
LABEL = {"timesfm": "TimesFM", "chronos": "Chronos-2", "moirai": "Moirai", "lstm": "LSTM",
         "sarima": "SARIMA", "persistence": "Persistência", "seasonal_naive": "Sazonal ingênuo"}
SHORT = {**LABEL, "persistence": "Persist.", "seasonal_naive": "Saz. ing."}
# Paleta categórica validada (ordem fixa); cinza só para a referência de contexto.
COLOR = {"timesfm": "#2a78d6", "chronos": "#eb6834", "moirai": "#1baf7a", "lstm": "#6250d6",
         "sarima": "#e87ba4", "persistence": "#008300", "seasonal_naive": "#7a7a7a"}
MARKER = {"timesfm": "o", "chronos": "s", "moirai": "^", "lstm": "D", "sarima": "v",
          "persistence": "x", "seasonal_naive": "+"}
STATION = {"porto_velho": "Porto Velho", "humaita": "Humaitá", "manicore": "Manicoré"}
STATIONS = ["porto_velho", "humaita", "manicore"]
PHASE = {"seca": "Seca", "enchente": "Enchente", "cheia": "Cheia", "vazante": "Vazante",
         "extremo_baixo": "Extremo baixo ($\\leq$ P10)", "extremo_alto": "Extremo alto ($\\geq$ P90)"}
TEXT_WIDTH_IN = 6.3  # 16 cm de largura útil no template SBC


def _style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
                         "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "legend.fontsize": 7.5,
                         "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.edgecolor": "#888", "axes.linewidth": 0.6,
                         "grid.color": "#e4e4e4", "grid.linewidth": 0.5, "lines.linewidth": 1.4,
                         "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.02})
    return plt


def _fmt(value: float, digits: int = 1) -> str:
    return f"{value:.{digits}f}".replace(".", "{,}")


def _load(cfg: ExperimentConfig) -> dict:
    d = cfg.results_dir / "evaluation"
    point = pd.read_csv(d / "point_metrics.csv")
    return {"point": point[point.scope == "point"], "window": pd.read_csv(d / "point_metrics_by_window.csv"),
            "prob": pd.read_csv(d / "probabilistic_metrics.csv"), "dm": pd.read_csv(d / "dm_tests.csv"),
            "mcs": pd.read_csv(d / "mcs.csv"), "friedman": json.loads((d / "friedman.json").read_text()),
            "strata": pd.read_csv(d / "stratified_metrics.csv"), "dir": d}


def _superior(dm: pd.DataFrame, block: int) -> pd.Series:
    """Critério pré-registrado: Holm significativo e IC do bootstrap sem o zero."""
    lo, hi = dm[f"ci_low_b{block}"], dm[f"ci_high_b{block}"]
    return dm.significant_holm & ((hi < 0) | (lo > 0))


# ----------------------------------------------------------------------------- figuras

def fig_horizon(data, out: Path, plt):
    point, prob = data["point"], data["prob"]
    fig, axes = plt.subplots(2, 3, figsize=(TEXT_WIDTH_IN, 3.6), sharex=True)
    for col, station in enumerate(STATIONS):
        for row, (frame, metric, label) in enumerate(((point, "mae", "MAE (cm)"), (prob, "crps", "CRPS (cm)"))):
            ax = axes[row, col]
            sub = frame[frame.station == station]
            for model in ORDER:
                s = sub[sub.model == model].sort_values("horizon")
                ax.plot(s.horizon, s[metric], color=COLOR[model], marker=MARKER[model], markersize=3.5,
                        label=LABEL[model], lw=1.0 if model in ("persistence", "seasonal_naive") else 1.4)
            ax.set_ylim(0, 250)
            ax.set_xticks([7, 15, 30, 60, 90])
            ax.grid(axis="y")
            if row == 0:
                ax.set_title(STATION[station])
            if col == 0:
                ax.set_ylabel(label)
            if row == 1:
                ax.set_xlabel("Horizonte $h$ (dias)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=7, frameon=False, bbox_to_anchor=(0.5, -0.04),
               handlelength=1.6, columnspacing=1.0)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(out / "horizon_mae_crps.pdf")
    plt.close(fig)


def fig_cd(data, out: Path, plt):
    fr = data["friedman"]
    ranks = dict(sorted(fr["mean_rank"].items(), key=lambda kv: kv[1]))
    cd = fr["nemenyi_cd"]
    k = len(ranks)
    fig, ax = plt.subplots(figsize=(TEXT_WIDTH_IN, 1.55))
    ax.set_xlim(0.8, k + 0.2)
    ax.set_ylim(0, 1)
    ax.axis("off")
    y0 = 0.82
    ax.plot([1, k], [y0, y0], color="#333", lw=0.8)
    for r in range(1, k + 1):
        ax.plot([r, r], [y0, y0 + 0.04], color="#333", lw=0.8)
        ax.text(r, y0 + 0.07, str(r), ha="center", va="bottom", fontsize=7.5)
    ax.plot([1, 1 + cd], [0.98, 0.98], color="#333", lw=1.2)
    ax.text(1 + cd / 2, 1.0, f"DC = {cd:.2f}".replace(".", ","), ha="center", va="bottom", fontsize=7.5)
    names = list(ranks)
    half = (k + 1) // 2
    for i, name in enumerate(names):
        r = ranks[name]
        left = i < half
        y = y0 - 0.14 - 0.13 * (i if left else k - 1 - i)
        xt = 0.9 if left else k + 0.1
        ax.plot([r, r, xt], [y0, y, y], color=COLOR[name], lw=1.0)
        ax.text(xt + (-0.03 if left else 0.03), y, f"{LABEL[name]} ({r:.2f})".replace(".", ","),
                ha="right" if left else "left", va="center", fontsize=7.5)
    # grupos sem diferença significativa (barras horizontais grossas)
    values = [ranks[n] for n in names]
    groups, j = [], 0
    for i in range(k):
        j = max(j, i)
        while j + 1 < k and values[j + 1] - values[i] <= cd:
            j += 1
        if j > i and not any(a <= i and j <= b for a, b in groups):
            groups.append((i, j))
    for g, (a, b) in enumerate(groups):
        yy = y0 - 0.06 - 0.05 * g
        ax.plot([values[a] - 0.03, values[b] + 0.03], [yy, yy], color="#222", lw=2.2, solid_capstyle="round")
    fig.savefig(out / "critical_difference.pdf")
    plt.close(fig)


def fig_relative(data, out: Path, plt, block: int):
    dm = data["dm"]
    sub = dm[(dm.metric == "abs_error") & (dm.model_b == "lstm") & dm.model_a.isin(FOUNDATION)].copy()
    sub["sup"] = _superior(sub, block)
    horizons = sorted(sub.horizon.unique())
    fig, axes = plt.subplots(1, 3, figsize=(TEXT_WIDTH_IN, 2.25), sharey=True)
    offsets = {"timesfm": -0.22, "chronos": 0.0, "moirai": 0.22}
    for ax, station in zip(axes, STATIONS):
        s = sub[sub.station == station]
        for model in FOUNDATION:
            m = s[s.model_a == model].set_index("horizon").loc[horizons]
            x = np.arange(len(horizons)) + offsets[model]
            gain = 100 * m.relative_diff.to_numpy()
            lo, hi = 100 * m.rel_ci_low.to_numpy(), 100 * m.rel_ci_high.to_numpy()
            ax.errorbar(x, gain, yerr=[gain - lo, hi - gain], fmt="none", ecolor=COLOR[model], elinewidth=1.0,
                        capsize=1.8)
            filled = m.sup.to_numpy()
            ax.scatter(x[filled], gain[filled], color=COLOR[model], marker=MARKER[model], s=18, zorder=3,
                       label=LABEL[model])
            ax.scatter(x[~filled], gain[~filled], facecolor="white", edgecolor=COLOR[model],
                       marker=MARKER[model], s=18, zorder=3, linewidths=1.0)
        ax.axhline(0, color="#555", lw=0.7)
        ax.set_xticks(range(len(horizons)), [str(h) for h in horizons])
        ax.set_title(STATION[station])
        ax.set_xlabel("Horizonte $h$ (dias)")
        ax.grid(axis="y")
    axes[0].set_ylabel("Redução do MAE vs. LSTM (%)")
    handles = [plt.Line2D([], [], color=COLOR[m], marker=MARKER[m], ls="", label=LABEL[m]) for m in FOUNDATION]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.06))
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(out / "relative_vs_lstm.pdf")
    plt.close(fig)


def fig_annual(data, out: Path, plt, horizon: int, first_year: int):
    window = data["window"]
    sub = window[(window.scope == "point") & (window.horizon == horizon)]
    models = ["timesfm", "chronos", "moirai", "lstm", "sarima"]
    fig, axes = plt.subplots(1, 3, figsize=(TEXT_WIDTH_IN, 2.1), sharey=True)
    for ax, station in zip(axes, STATIONS):
        s = sub[sub.station == station]
        for model in models:
            m = s[s.model == model].sort_values("window")
            ax.plot(first_year + m.window, m.mae, color=COLOR[model], marker=MARKER[model], markersize=3.2,
                    label=LABEL[model])
        ax.set_title(STATION[station])
        ax.set_xticks(range(first_year, first_year + 8, 2))
        ax.grid(axis="y")
        ax.set_xlabel("Janela de teste (ano das origens)")
    axes[0].set_ylabel(f"MAE (cm), $h={horizon}$")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, -0.07))
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(out / "annual_mae.pdf")
    plt.close(fig)


def fig_case(cfg: ExperimentConfig, out: Path, plt, station: str, origin: str):
    import matplotlib.dates as mdates
    from ..protocol import Protocol
    series = Protocol(cfg).series[station]
    origin = pd.Timestamp(origin)
    models = ["timesfm", "chronos", "lstm"]
    fig, axes = plt.subplots(1, 3, figsize=(TEXT_WIDTH_IN, 2.0), sharey=True)
    start, stop = origin - pd.Timedelta(days=120), origin + pd.Timedelta(days=cfg.max_horizon)
    mask = (series.dates >= start) & (series.dates <= stop)
    for ax, model in zip(axes, models):
        frame = pd.read_csv(cfg.results_dir / model / "test_predictions.csv.gz",
                            usecols=["station", "seed", "origin", "target_date", "y_pred", "q0.1", "q0.9"])
        f = frame[(frame.station == station) & (frame.origin == str(origin.date()))]
        f = f.groupby("target_date", as_index=False)[["y_pred", "q0.1", "q0.9"]].mean()
        dates = pd.to_datetime(f.target_date)
        ax.plot(series.dates[mask], series.values[mask] / 100, color="#222", lw=1.0, label="Observado")
        ax.fill_between(dates, f["q0.1"] / 100, f["q0.9"] / 100, color=COLOR[model], alpha=0.22, lw=0,
                        label="Intervalo 80%")
        ax.plot(dates, f.y_pred / 100, color=COLOR[model], lw=1.4, label="Mediana")
        ax.axvline(origin, color="#888", lw=0.7, ls="--")
        ax.set_title(LABEL[model] + (" (média de 3 sementes)" if model == "lstm" else ""))
        ax.grid(axis="y")
        ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[5, 7, 9, 11]))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%m/%Y"))
    axes[0].set_ylabel("Cota (m)")
    handles = [plt.Line2D([], [], color="#222", lw=1.0, label="Observado"),
               plt.Line2D([], [], color="#555", lw=1.4, label="Mediana prevista"),
               plt.Rectangle((0, 0), 1, 1, color="#555", alpha=0.25, label="Intervalo de 80%")]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.08))
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(out / "case_2023.pdf")
    plt.close(fig)


# ----------------------------------------------------------------------------- tabelas

def _bold_min(values: dict, digits=1) -> dict:
    best = min(values.values())
    return {k: ("\\textbf{" + _fmt(v, digits) + "}" if np.isclose(v, best) else _fmt(v, digits))
            for k, v in values.items()}


def table_point(data, out: Path, block: int):
    point, dm, mcs = data["point"], data["dm"], data["mcs"]
    d = dm[(dm.metric == "abs_error") & (dm.model_b == "lstm")].copy()
    d["sup"] = _superior(d, block)
    sup = {(r.station, r.horizon, r.model_a): r.sup and r.mean_diff < 0 for r in d.itertuples()}
    inmcs = {(r.station, r.horizon, r.model): r.in_mcs for r in mcs[mcs.metric == "abs_error"].itertuples()}
    lines = ["\\begin{tabular}{llrrrrrrr}", "\\toprule",
             "Estação & $h$ & " + " & ".join(SHORT[m] for m in ORDER) + " \\\\", "\\midrule"]
    for i, station in enumerate(STATIONS):
        for j, h in enumerate(sorted(point.horizon.unique())):
            row = point[(point.station == station) & (point.horizon == h)].set_index("model").mae
            cells = _bold_min({m: row[m] for m in ORDER})
            for m in ORDER:
                mark = ""
                if sup.get((station, h, m)):
                    mark += "$^{\\dagger}$"
                if inmcs.get((station, h, m)):
                    mark = "\\underline{" + cells[m] + "}" + mark
                    cells[m] = mark
                else:
                    cells[m] = cells[m] + mark
            name = STATION[station] if j == 0 else ""
            lines.append(f"{name} & {h} & " + " & ".join(cells[m] for m in ORDER) + " \\\\")
        if i < len(STATIONS) - 1:
            lines.append("\\midrule")
    lines += ["\\bottomrule", "\\end{tabular}"]
    (out / "point_mae.tex").write_text("\n".join(lines) + "\n")


def table_probabilistic(data, out: Path):
    prob = data["prob"]
    models = ["timesfm", "chronos", "moirai", "lstm", "sarima", "persistence"]
    horizons = [7, 30, 90]
    # célula: CRPS (cobertura do intervalo de 80%, em %)
    lines = ["\\begin{tabular}{ll" + "c" * len(models) + "}", "\\toprule",
             "Estação & $h$ & " + " & ".join(SHORT[m] for m in models) + " \\\\", "\\midrule"]
    for i, station in enumerate(STATIONS):
        for j, h in enumerate(horizons):
            s = prob[(prob.station == station) & (prob.horizon == h)].set_index("model")
            crps = _bold_min({m: s.loc[m, "crps"] for m in models})
            cells = [f"{crps[m]} ({int(round(100 * s.loc[m, 'coverage80']))})" for m in models]
            lines.append(f"{STATION[station] if j == 0 else ''} & {h} & " + " & ".join(cells) + " \\\\")
        if i < len(STATIONS) - 1:
            lines.append("\\midrule")
    lines += ["\\bottomrule", "\\end{tabular}"]
    (out / "probabilistic.tex").write_text("\n".join(lines) + "\n")


def table_contrasts(data, out: Path, blocks: list[int], primary: int):
    dm = data["dm"]
    rows = []
    order = [("timesfm", "lstm"), ("chronos", "lstm"), ("moirai", "lstm"), ("timesfm", "sarima"),
             ("chronos", "sarima"), ("moirai", "sarima"), ("timesfm", "seasonal_naive"),
             ("chronos", "seasonal_naive"), ("moirai", "seasonal_naive"), ("timesfm", "chronos"),
             ("timesfm", "moirai"), ("chronos", "moirai")]
    lines = ["\\begin{tabular}{l" + "cc" * 2 + "c}", "\\toprule",
             "& \\multicolumn{2}{c}{MAE} & \\multicolumn{2}{c}{CRPS} & Sensib. MAE \\\\",
             "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(lr){6-6}",
             "Contraste $A$ vs. $B$ & $A$ sup. & $B$ sup. & $A$ sup. & $B$ sup. & "
             + "/".join(f"b{b}" for b in blocks) + " \\\\", "\\midrule"]
    for a, b in order:
        cells = []
        for metric in ("abs_error", "crps"):
            s = dm[(dm.metric == metric) & (dm.model_a == a) & (dm.model_b == b)]
            sup = _superior(s, primary)
            cells += [str(int((sup & (s.mean_diff < 0)).sum())), str(int((sup & (s.mean_diff > 0)).sum()))]
        s = dm[(dm.metric == "abs_error") & (dm.model_a == a) & (dm.model_b == b)]
        sens = "/".join(str(int((_superior(s, bl) & (s.mean_diff < 0)).sum())) for bl in blocks)
        rows.append((a, b))
        lines.append(f"{LABEL[a]} vs. {LABEL[b]} & " + " & ".join(cells) + f" & {sens} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    (out / "contrasts.tex").write_text("\n".join(lines) + "\n")


def table_strata(data, out: Path, horizon: int):
    strata = data["strata"]
    models = ["timesfm", "chronos", "moirai", "lstm", "sarima"]
    s = strata[(strata.horizon == horizon) & strata.group_type.isin(["phase", "extreme"])
               & strata.model.isin(models)].copy()
    s["weighted"] = s.mae * s.n
    pooled = s.groupby(["group", "model"]).agg(weighted=("weighted", "sum"), n=("n", "sum")).reset_index()
    pooled["mae"] = pooled.weighted / pooled.n
    lines = ["\\begin{tabular}{lr" + "r" * len(models) + "}", "\\toprule",
             "Grupo & $n$ & " + " & ".join(SHORT[m] for m in models) + " \\\\", "\\midrule"]
    for group in ("seca", "enchente", "cheia", "vazante", "extremo_baixo", "extremo_alto"):
        p = pooled[pooled.group == group].set_index("model")
        cells = _bold_min({m: p.loc[m, "mae"] for m in models})
        n = int(p.loc["timesfm", "n"])
        if group == "extremo_baixo":
            lines.append("\\midrule")
        lines.append(f"{PHASE[group]} & {n} & " + " & ".join(cells[m] for m in models) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    (out / "strata.tex").write_text("\n".join(lines) + "\n")


def table_configurations(cfg: ExperimentConfig, out: Path):
    from ..io import read_json
    rows = []
    for model in ["timesfm", "chronos", "moirai", "lstm", "sarima"]:
        sel = read_json(cfg.results_dir / model / "manifest.json")["selected"]
        cells = []
        for station in STATIONS:
            c = sel[station]["configuration"]
            if model == "lstm":
                epochs = [str(v.get("epochs")) for v in sel[station]["validation_models"].values()]
                cells.append(f"$L$={c['context_length']}, $U$={c['hidden_size']}; ép. {'/'.join(epochs)}")
            elif model == "sarima":
                cells.append("(" + ",".join(map(str, c["order"])) + ")")
            else:
                cells.append(f"$L$={c['context_length']}")
        rows.append(f"{LABEL[model]} & " + " & ".join(cells) + " \\\\")
    lines = ["\\begin{tabular}{llll}", "\\toprule",
             "Modelo & " + " & ".join(STATION[s] for s in STATIONS) + " \\\\", "\\midrule", *rows,
             "\\bottomrule", "\\end{tabular}"]
    (out / "configurations.tex").write_text("\n".join(lines) + "\n")


# ----------------------------------------------------------------------------- evidência

def evidence(cfg: ExperimentConfig, data, block: int) -> dict:
    point, dm, mcs, prob = data["point"], data["dm"], data["mcs"], data["prob"]
    ev = {"friedman": data["friedman"], "mae": {}, "crps": {}, "coverage80": {}, "relative_vs_lstm": {},
          "superior_counts": {}, "mcs_counts": {}}
    for r in point.itertuples():
        ev["mae"].setdefault(r.station, {}).setdefault(str(r.horizon), {})[r.model] = round(r.mae, 1)
    for r in prob.itertuples():
        ev["crps"].setdefault(r.station, {}).setdefault(str(r.horizon), {})[r.model] = round(r.crps, 1)
        ev["coverage80"].setdefault(r.station, {}).setdefault(str(r.horizon), {})[r.model] = round(r.coverage80, 3)
    d = dm.copy()
    d["sup"] = _superior(d, block)
    for (metric, a, b), g in d.groupby(["metric", "model_a", "model_b"]):
        ev["superior_counts"][f"{metric}:{a}>{b}"] = int((g.sup & (g.mean_diff < 0)).sum())
        ev["superior_counts"][f"{metric}:{b}>{a}"] = int((g.sup & (g.mean_diff > 0)).sum())
    for r in d[(d.metric == "abs_error") & (d.model_b == "lstm")].itertuples():
        ev["relative_vs_lstm"].setdefault(r.model_a, {}).setdefault(r.station, {})[str(r.horizon)] = {
            "gain": round(r.relative_diff, 3), "ci": [round(r.rel_ci_low, 3), round(r.rel_ci_high, 3)],
            "p_holm": float(r.p_holm), "superior": bool(r.sup)}
    for metric, g in mcs.groupby("metric"):
        ev["mcs_counts"][metric] = g[g.in_mcs].groupby("model").size().to_dict()
    ev["n_contrasts"] = int(len(dm))
    ev["significant_holm"] = int(dm.significant_holm.sum())
    return ev


def build_report(cfg: ExperimentConfig, out_dir: str | Path = "paper", case_station: str = "manicore",
                 case_origin: str | None = None) -> None:
    out = Path(out_dir)
    out = out if out.is_absolute() else PROJECT_DIR / out
    figures, tables = out / "figures", out / "tables"
    figures.mkdir(parents=True, exist_ok=True)
    tables.mkdir(parents=True, exist_ok=True)
    settings = cfg.raw.get("evaluation", {})
    block = int(settings.get("primary_block", 13))
    blocks = [int(b) for b in settings.get("block_lengths", [7, 13, 26])]
    data = _load(cfg)
    plt = _style()
    first_year = int(pd.Timestamp(cfg.raw["test"]["fit_ends"][0]).year) + 1
    fig_horizon(data, figures, plt)
    fig_cd(data, figures, plt)
    fig_relative(data, figures, plt, block)
    fig_annual(data, figures, plt, horizon=30, first_year=first_year)
    if case_origin is None:
        case_origin = _case_origin(cfg, case_station)
    fig_case(cfg, figures, plt, case_station, case_origin)
    table_point(data, tables, block)
    table_probabilistic(data, tables)
    table_contrasts(data, tables, blocks, block)
    table_strata(data, tables, horizon=30)
    table_configurations(cfg, tables)
    ev = evidence(cfg, data, block)
    ev["case"] = {"station": case_station, "origin": case_origin}
    write_json(out / "evidence.json", ev)
    print(f"Figuras em {figures}; tabelas em {tables}; caso: {case_station} {case_origin}")


def _case_origin(cfg: ExperimentConfig, station: str) -> str:
    """Regra fixa: origem de 2023 cujo alvo a 60 dias tem a menor cota observada (seca de 2023)."""
    from ..protocol import Protocol
    protocol = Protocol(cfg)
    origins = [o for o in protocol.test_origins() if o.year == 2023]
    if not origins:
        raise ValueError("Sem origens de 2023 para o caso")
    series = protocol.series[station]
    values = pd.Series(series.values, index=series.dates)
    best = min(origins, key=lambda o: values.get(o + pd.Timedelta(days=60), np.inf))
    return str(pd.Timestamp(best).date())

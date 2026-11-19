"""Generate manuscript tables and vector figures from the completed experiment."""
from pathlib import Path
import json
import os
import tempfile
os.environ.setdefault('MPLCONFIGDIR', str(Path(tempfile.gettempdir()) / 'river_stage_matplotlib'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RESULTS = ROOT / 'experiments/river_stage_v1'
STATIONS = {'humaita': 'Humaitá', 'manicore': 'Manicoré', 'porto_velho': 'Porto Velho'}
MODELS = {'persistence': ('Persistência', '#666666', 'o'), 'sarima': ('SARIMA', '#D55E00', 's'),
          'lstm': ('LSTM', '#0072B2', '^'), 'timesfm': ('TimesFM', '#009E73', 'D'),
          'seasonal_naive': ('Sazonal', '#CC79A7', 'v')}

def number(value, digits=1):
    return f'{value:.{digits}f}'.replace('.', ',')

def main():
    summary = pd.read_csv(RESULTS / 'comparison/metrics_summary.csv')
    summary = summary[summary.scope == 'point']
    seasonal = pd.read_csv(RESULTS / 'robustness/overall_metrics.csv')
    seasonal = seasonal[seasonal.model == 'seasonal_naive'].copy()
    seasonal['mae_mean'] = seasonal.mae_cm
    seasonal['rmse_mean'] = seasonal.rmse_cm
    seasonal['mae_seed_std'] = seasonal['rmse_seed_std'] = 0.0
    summary = pd.concat([summary, seasonal], ignore_index=True)
    (HERE / 'figures').mkdir(exist_ok=True)
    (HERE / 'tables').mkdir(exist_ok=True)
    rows = []
    for station, label in STATIONS.items():
        for h in (7, 15, 30, 60, 90):
            subset = summary[(summary.station == station) & (summary.horizon == h)].set_index('model')
            cells = [label if h == 7 else '', str(h)]
            for model in MODELS:
                r = subset.loc[model]
                value = number(r.mae_mean)
                if model == 'timesfm':
                    value = r'\textbf{' + value + '}'
                cells.append(value)
            rows.append(' & '.join(cells) + r' \\')
        rows.append(r'\midrule')
    (HERE/'tables/errors.tex').write_text(r'\begin{tabular}{lrrrrrr}'+'\n'+r'\toprule'+'\n'+r'Estação & $h$ & Persist. & SARIMA & LSTM & TimesFM & Sazonal \\'+'\n'+r'\midrule'+'\n'+'\n'.join(rows[:-1])+'\n'+r'\bottomrule'+'\n'+r'\end{tabular}'+'\n')
    lstm = json.loads((RESULTS/'lstm/manifest.json').read_text())
    tfm = json.loads((RESULTS/'timesfm/manifest.json').read_text())
    rows = []
    for station, label in STATIONS.items():
        chosen = lstm['selected'][station]
        c = chosen['configuration']
        epochs = ', '.join(str(chosen['test_models'][str(s)]['epochs']) for s in (17,42,123))
        tf_context = tfm['selected'][station]['configuration']['context_length']
        rows.append(f"{label} & {c['context_length']} / {c['hidden_size']} & {epochs} & {tf_context}" + r' \\')
    (HERE/'tables/configurations.tex').write_text(r'\begin{tabular}{lrrr}'+'\n'+r'\toprule'+'\n'+r'Estação & LSTM: $L/U$ & Épocas finais & TimesFM: $L$ \\'+'\n'+r'\midrule'+'\n'+'\n'.join(rows)+'\n'+r'\bottomrule'+'\n'+r'\end{tabular}'+'\n')
    style = {'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,'axes.spines.right':False,
             'pdf.fonttype':42,'ps.fonttype':42}
    with plt.rc_context(style):
        yearly = pd.read_csv(RESULTS/'robustness/stratified_metrics.csv')
        yearly = yearly[yearly.group_type == 'year'].copy()
        yearly['year'] = pd.to_numeric(yearly['group'], errors='raise').astype(int)
        years = [2021, 2022, 2023]
        horizons = [7, 15, 30, 60, 90]
        selected = yearly[yearly.horizon.isin(horizons)]
        keys = ['station', 'year', 'model', 'horizon']
        expected = pd.MultiIndex.from_product(
            [STATIONS, years, MODELS, horizons], names=keys)
        indexed = selected.set_index(keys).sort_index()
        if not indexed.index.is_unique or not indexed.index.sort_values().equals(expected.sort_values()):
            raise ValueError('Incomplete or duplicate annual results for manuscript figure')
        if selected[['mae_cm', 'n_origins']].isna().any().any():
            raise ValueError('Annual results contain missing values or sample counts')
        if (selected.groupby(['horizon', 'year']).n_origins.nunique() != 1).any():
            raise ValueError('Annual origin counts differ across stations or models')
        overall_keys = ['station', 'model', 'horizon']
        overall = summary.set_index(overall_keys).sort_index()
        expected_overall = pd.MultiIndex.from_product([STATIONS, MODELS, horizons], names=overall_keys)
        if not overall.index.is_unique or not overall.index.sort_values().equals(expected_overall.sort_values()):
            raise ValueError('Incomplete or duplicate overall results for manuscript figure')
        maximum = max(selected.mae_cm.max(), summary.mae_mean.max()) * 1.08
        fig, axs = plt.subplots(1, 3, figsize=(9, 3.3), sharex=True, sharey=True)
        for j, (station, label) in enumerate(STATIONS.items()):
            ax = axs[j]
            for model, (name, color, marker) in MODELS.items():
                d = overall.loc[(station, model)].reindex(horizons)
                ax.plot(horizons, d.mae_mean, label=name, color=color, marker=marker,
                        ms=4, lw=1.6)
            ax.set_title(label, fontsize=12)
            ax.set_xticks(horizons); ax.set_xlabel('Horizonte (dias)')
            ax.grid(axis='y', alpha=.22)
        axs[0].set_ylabel('MAE (cm)'); axs[0].set_ylim(0, maximum)
        handles, labels = axs[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc='lower center', ncol=5, frameon=False, fontsize=9)
        fig.tight_layout(rect=(0, .12, 1, 1), w_pad=.8)
        fig.savefig(HERE/'figures/overall_horizon_mae.pdf', bbox_inches='tight')
        fig.savefig(HERE/'figures/overall_horizon_mae.png', dpi=300, bbox_inches='tight')
        plt.close(fig)
        fig, axs = plt.subplots(3, 3, figsize=(9, 8), sharex=True, sharey=True)
        for i, year in enumerate(years):
            for j, (station, label) in enumerate(STATIONS.items()):
                ax = axs[i, j]
                for model, (name, color, marker) in MODELS.items():
                    d = indexed.loc[(station, year, model)].reindex(horizons)
                    ax.plot(horizons, d.mae_cm, label=name, color=color, marker=marker,
                            ms=4, lw=1.6)
                ax.set_xticks(horizons)
                ax.grid(axis='y', alpha=.22)
                if i == 0:
                    ax.set_title(label, fontsize=12)
                if j == 0:
                    ax.set_ylabel(f'{year}\nMAE (cm)', fontsize=11)
                if i == len(years)-1:
                    ax.set_xlabel('Horizonte (dias)')
        axs[0, 0].set_ylim(0, maximum)
        fig.legend(handles, labels, loc='lower center', ncol=5, frameon=False, fontsize=9)
        fig.tight_layout(rect=(0, .055, 1, 1), h_pad=.8, w_pad=.8)
        fig.savefig(HERE/'figures/annual_horizon_mae.pdf', bbox_inches='tight')
        fig.savefig(HERE/'figures/annual_horizon_mae.png', dpi=300, bbox_inches='tight')
        plt.close(fig)
        paired = pd.read_csv(RESULTS/'robustness/paired_mae_differences.csv')
        paired = paired[(paired.block_origins == 13) & (paired.comparator == 'lstm')]
        fig, axs = plt.subplots(1, 3, figsize=(8.2, 3.2), sharey=True)
        for ax, (station, label) in zip(axs, STATIONS.items()):
            d = paired[paired.station == station].sort_values('horizon')
            x = range(len(d))
            ax.errorbar(x, d.difference_mae_cm,
                        yerr=[d.difference_mae_cm-d.bonferroni_ci_low,
                              d.bonferroni_ci_high-d.difference_mae_cm],
                        fmt='D', color='#0072B2', capsize=3, markersize=4, lw=1.2)
            ax.axhline(0, color='#333333', ls='--', lw=.8)
            ax.set_title(label, fontsize=12); ax.set_xlabel('Horizonte (dias)')
            ax.set_xticks(list(x), list(d.horizon)); ax.grid(axis='y', alpha=.22)
        axs[0].set_ylabel('Diferença de MAE (cm)')
        fig.tight_layout()
        fig.savefig(HERE/'figures/paired.pdf', bbox_inches='tight')
        fig.savefig(HERE/'figures/paired.png', dpi=300, bbox_inches='tight')
        plt.close(fig)
    print('Generated manuscript assets from the existing point-forecast results.')

if __name__ == '__main__':
    main()

"""Leitura dos arquivos de cota da ANA (Hidroweb) e preparação das séries diárias.

Regras (idênticas ao v1):
- Somente registros com NivelConsistencia == 2 (consistidos).
- Humaitá: lacunas preenchidas primeiro com a estação doadora Santo Antônio
  (sem correção de referência de nível) e, depois, interpolação linear interna.
- A coluna ``source`` registra a origem de cada valor: ``observed``, ``donor``
  ou ``interpolated``. A avaliação usa apenas alvos ``observed``.
"""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import pandas as pd

from .io import PROJECT_DIR

RAW_DIR = PROJECT_DIR / "data" / "raw"
STAGE_COLUMNS = [f"Cota{day:02d}" for day in range(1, 32)]
HEADER_PREFIX = "EstacaoCodigo;NivelConsistencia;"
DONOR_CODE = "15629000"           # Santo Antônio: apenas doadora, nunca alvo/covariável
DONOR_TARGETS = ("15630000",)     # Humaitá
SOURCE_LABELS = ("observed", "donor", "interpolated")


def find_stage_file(code: str, raw_dir: Path = RAW_DIR) -> Path:
    matches = sorted(Path(raw_dir).rglob(f"{code}_Cotas.csv"))
    if len(matches) != 1:
        raise ValueError(f"Esperado exatamente um arquivo de cotas para {code}; encontrado {len(matches)}")
    return matches[0]


def load_ana_stage(path: str | Path, consistency: str = "2") -> pd.Series:
    """Converte registros mensais (Cota01..Cota31) em uma série diária."""
    path = Path(path)
    with path.open(encoding="latin-1") as source:
        for header_line, line in enumerate(source):
            if line.startswith(HEADER_PREFIX):
                break
        else:
            raise ValueError(f"Cabeçalho não encontrado em {path}")
    data = pd.read_csv(path, sep=";", encoding="latin-1", skiprows=header_line,
                       dtype=str, low_memory=False)
    missing = {"Data", "NivelConsistencia", *STAGE_COLUMNS}.difference(data.columns)
    if missing:
        raise ValueError(f"Colunas ausentes em {path}: {', '.join(sorted(missing))}")
    data = data.loc[data["NivelConsistencia"].str.strip() == consistency]
    long = data.melt(id_vars="Data", value_vars=STAGE_COLUMNS, var_name="day", value_name="river_stage")
    reference = pd.to_datetime(long["Data"], format="%d/%m/%Y", errors="coerce")
    if reference.isna().any():
        raise ValueError(f"Data de referência inválida em {path}")
    long["date"] = pd.to_datetime({"year": reference.dt.year, "month": reference.dt.month,
                                   "day": long["day"].str[4:].astype(int)}, errors="coerce")
    long["river_stage"] = pd.to_numeric(long["river_stage"].str.replace(",", ".", regex=False),
                                        errors="coerce")
    long = long.dropna(subset=["date", "river_stage"])
    long = long[long["river_stage"].abs() != float("inf")]
    long = long.drop_duplicates(subset="date", keep="first").sort_values("date")
    return long.set_index("date")["river_stage"].astype(float)


def prepare_station(code: str, start: str, end: str, raw_dir: Path = RAW_DIR) -> tuple[pd.DataFrame, dict]:
    calendar = pd.date_range(start, end, freq="D", name="date")
    series = load_ana_stage(find_stage_file(code, raw_dir)).reindex(calendar)
    source = pd.Series("observed", index=calendar, dtype=object)
    source[series.isna()] = None
    report = {"code": code, "days": len(calendar), "originally_missing": int(series.isna().sum()),
              "donor": 0, "interpolated": 0}
    if code in DONOR_TARGETS:
        donor = load_ana_stage(find_stage_file(DONOR_CODE, raw_dir)).reindex(calendar)
        fill = series.isna() & donor.notna()
        series = series.fillna(donor)
        source[fill] = "donor"
        before = series.isna()
        series = series.interpolate(method="linear", limit_area="inside")
        interpolated = before & series.notna()
        source[interpolated] = "interpolated"
        report.update(donor=int(fill.sum()), interpolated=int(interpolated.sum()))
    if series.isna().any():
        examples = ", ".join(series.index[series.isna()].strftime("%Y-%m-%d")[:5])
        raise ValueError(f"Estação {code}: {int(series.isna().sum())} dias faltantes após o "
                         f"processamento (ex.: {examples})")
    frame = pd.DataFrame({"date": calendar, "river_stage": series.to_numpy(), "source": source.to_numpy()})
    return frame, report


def missing_intervals(code: str, start: str, end: str, raw_dir: Path = RAW_DIR) -> list[tuple[date, date]]:
    """Intervalos inclusivos sem observação consistida (diagnóstico)."""
    observed = set(load_ana_stage(find_stage_file(code, raw_dir)).index.date)
    current, last = pd.Timestamp(start).date(), pd.Timestamp(end).date()
    gaps, gap_start = [], None
    while current <= last:
        if current not in observed and gap_start is None:
            gap_start = current
        elif current in observed and gap_start is not None:
            gaps.append((gap_start, current - timedelta(days=1)))
            gap_start = None
        current += timedelta(days=1)
    if gap_start is not None:
        gaps.append((gap_start, last))
    return gaps

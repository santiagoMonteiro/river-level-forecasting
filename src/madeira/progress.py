"""Barras de progresso só em terminais interativos; não afetam resultados."""

import os
import sys

from tqdm import tqdm

SHOW = os.environ.get("MADEIRA_PROGRESS", "1") != "0"


def progress(iterable=None, **options):
    return tqdm(iterable, disable=not SHOW or not sys.stderr.isatty(), dynamic_ncols=True,
                mininterval=0.5, **options)


def status(message: str) -> None:
    tqdm.write(message)

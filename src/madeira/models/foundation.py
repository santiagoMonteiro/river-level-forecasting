"""Modelos fundacionais pré-treinados, sem ajuste local de pesos (zero-shot).

O único hiperparâmetro selecionado na validação é o comprimento de contexto.
Checkpoints são carregados uma vez por processo e fixados por revisão
(commit do Hugging Face). A previsão pontual é a mediana (quantil 0,5).

- TimesFM 3.0 (google/timesfm-3.0-pytorch): quantis nativos 0,1..0,9.
- Chronos-2 / Chronos-Bolt (amazon/*): quantis 0,1..0,9 (entre os nativos).
- Moirai 2.0 (Salesforce/moirai-2.0-R-small): quantis nativos 0,1..0,9.
  Executado no ambiente .venv-moirai (uni2ts exige torch<2.5).
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from ..io import PROJECT_DIR
from ..progress import progress, status
from .base import Forecast, ForecastModel, select_levels

CACHE_DIR = PROJECT_DIR / ".model_cache"
NATIVE_LEVELS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
_LOADED: dict[tuple, tuple[object, dict]] = {}


def snapshot(checkpoint: str, revision: str, patterns=None) -> tuple[str, str]:
    from huggingface_hub import snapshot_download

    path = snapshot_download(checkpoint, revision=revision, cache_dir=str(CACHE_DIR),
                             allow_patterns=patterns)
    return path, Path(path).name


class _Pretrained(ForecastModel):
    def _load(self):
        key = (self.name, self.settings["checkpoint"], self.settings.get("revision", "main"),
               self.settings.get("device", "cpu"))
        if key not in _LOADED:
            start = time.perf_counter()
            status(f"Carregando {self.settings['checkpoint']} ({key[2]}) em {key[3]}")
            model, info = self._load_checkpoint(*key[1:])
            info.update(checkpoint=key[1], requested_revision=key[2], device=key[3],
                        checkpoint_load_seconds=time.perf_counter() - start)
            _LOADED[key] = (model, info)
        model, info = _LOADED[key]
        self.metadata.update(info, fine_tuned=False, point_forecast="median")
        return model

    def fit(self, train, validation=None, fixed_epochs=None):
        if len(train) < self.context():
            raise ValueError("Histórico de ajuste menor que o contexto")
        self._load()

    def predict(self, histories):
        model = self._load()
        context = self._check_context(histories)
        batch = int(self.settings.get("batch_size", 16))
        contexts = [np.asarray(h[-context:], dtype=np.float32) for h in histories]
        points, quantiles = [], []
        for start in progress(range(0, len(contexts), batch), desc=f"{self.name} lotes", unit="lote", leave=False):
            p, q = self._predict_batch(model, contexts[start:start + batch])
            points.append(p)
            quantiles.append(q)
        point = np.concatenate(points).astype(float)
        q = np.concatenate(quantiles).astype(float) if self.levels else None
        return Forecast(point, q)


class TimesFM(_Pretrained):
    name = "timesfm"

    def _load_checkpoint(self, checkpoint, revision, device):
        path, resolved = snapshot(checkpoint, revision, ["*.json", "*.safetensors"])
        from timesfm3.torch import TimesFM3Forecaster
        return TimesFM3Forecaster.from_pretrained(path, device=device), {"resolved_revision": resolved}

    def _predict_batch(self, model, contexts):
        outputs = list(model.predict_batch(contexts, horizon=self.horizon, return_quantiles=bool(self.levels),
                                           use_symmetric_averaging=False))
        if len(outputs) != len(contexts):
            raise ValueError("TimesFM devolveu número inesperado de previsões")
        point = np.stack([np.asarray(o.forecast, dtype=float).reshape(-1) for o in outputs])
        quantiles = None
        if self.levels:
            idx = select_levels(NATIVE_LEVELS, self.levels)
            quantiles = np.stack([np.asarray(o.quantiles, dtype=float)[:, idx] for o in outputs])
        return point, quantiles


class Chronos(_Pretrained):
    name = "chronos"

    def _load_checkpoint(self, checkpoint, revision, device):
        path, resolved = snapshot(checkpoint, revision)
        from chronos import BaseChronosPipeline
        pipeline = BaseChronosPipeline.from_pretrained(path, device_map=device)
        return pipeline, {"resolved_revision": resolved, "pipeline": type(pipeline).__name__}

    def _predict_batch(self, model, contexts):
        import torch

        levels = list(self.levels) if self.levels else [0.5]
        inputs = [torch.tensor(c) for c in contexts]
        quantiles, _ = model.predict_quantiles(inputs, prediction_length=self.horizon, quantile_levels=levels)
        if isinstance(quantiles, list):   # Chronos-2 devolve lista (variáveis, H, Q) por série
            quantiles = np.stack([np.asarray(q)[0] for q in quantiles])
        else:
            quantiles = np.asarray(quantiles)
        quantiles = np.sort(quantiles.astype(float), axis=-1)
        point = quantiles[:, :, levels.index(0.5)]
        return point, (quantiles if self.levels else None)


class Moirai(_Pretrained):
    name = "moirai"

    def _load_checkpoint(self, checkpoint, revision, device):
        path, resolved = snapshot(checkpoint, revision)
        from uni2ts.model.moirai2 import Moirai2Module
        module = Moirai2Module.from_pretrained(path)
        return module, {"resolved_revision": resolved,
                        "quantile_levels": list(getattr(module, "quantile_levels", NATIVE_LEVELS))}

    def _forecaster(self, module):
        from uni2ts.model.moirai2 import Moirai2Forecast
        key = self.context()
        cache = getattr(module, "_madeira_forecasters", {})
        if key not in cache:
            cache[key] = Moirai2Forecast(module=module, prediction_length=self.horizon, context_length=key,
                                         target_dim=1, feat_dynamic_real_dim=0, past_feat_dynamic_real_dim=0)
            cache[key].to(self.settings.get("device", "cpu"))
            module._madeira_forecasters = cache
        return cache[key]

    def _predict_batch(self, module, contexts):
        raw = np.asarray(self._forecaster(module).predict([c[:, None] for c in contexts]), dtype=float)
        raw = raw.reshape(len(contexts), -1, self.horizon)               # (n, Q, H)
        native = list(getattr(module, "quantile_levels", NATIVE_LEVELS))
        if raw.shape[1] != len(native):
            raise ValueError(f"Moirai devolveu {raw.shape[1]} quantis; esperado {len(native)}")
        quantiles = np.sort(np.transpose(raw, (0, 2, 1)), axis=-1)       # (n, H, Q)
        point = quantiles[:, :, select_levels(native, (0.5,))[0]]
        if not self.levels:
            return point, None
        return point, quantiles[:, :, select_levels(native, self.levels)]

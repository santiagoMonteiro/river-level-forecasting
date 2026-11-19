"""LSTM direta de H saídas, normalização só com o período de ajuste.

``loss = "mae"``: uma saída por dia (v1). ``loss = "pinball"``: H x Q saídas
treinadas com perda quantílica média; a previsão pontual é o quantil 0,5.
Parada antecipada usa o MAE nos horizontes principais (alvos observados).
"""

from __future__ import annotations

import copy
import random

import numpy as np

from ..progress import progress, status
from .base import Forecast, ForecastModel


def _torch():
    import torch
    from torch import nn
    return torch, nn


class LSTMForecaster(ForecastModel):
    name = "lstm"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.horizons = tuple(self.settings["horizons"])   # injetado pelo runner
        self.loss = self.settings.get("loss", "mae")
        if self.loss not in ("mae", "pinball"):
            raise ValueError("loss deve ser 'mae' ou 'pinball'")
        if self.loss == "pinball" and not self.levels:
            raise ValueError("loss='pinball' exige quantis no experimento")
        self.device = self.settings.get("device", "cpu")
        self.metadata.update(device=self.device, loss=self.loss)

    # ------------------------------------------------------------ network
    def _build(self):
        torch, nn = _torch()
        outputs = self.horizon * (len(self.levels) if self.loss == "pinball" else 1)

        class Network(nn.Module):
            def __init__(self, hidden_size, layers):
                super().__init__()
                self.recurrent = nn.LSTM(1, hidden_size, num_layers=layers, batch_first=True)
                self.output = nn.Linear(hidden_size, outputs)

            def forward(self, values):
                _, (hidden, _) = self.recurrent(values)
                return self.output(hidden[-1])

        return Network(self.candidate["hidden_size"], self.candidate.get("layers", 1)).to(self.device)

    def _loss(self, prediction, target):
        torch, nn = _torch()
        if self.loss == "mae":
            return nn.functional.l1_loss(prediction, target)
        q = torch.tensor(self.levels, dtype=prediction.dtype, device=prediction.device)
        prediction = prediction.view(len(prediction), self.horizon, len(self.levels))
        error = target[:, :, None] - prediction
        return torch.maximum(q * error, (q - 1) * error).mean()

    # ---------------------------------------------------------------- fit
    def fit(self, train, validation=None, fixed_epochs=None):
        torch, nn = _torch()
        from torch.utils.data import DataLoader, Dataset

        seed = self.seed
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.set_num_threads(int(self.settings.get("threads", 4)))
        torch.use_deterministic_algorithms(True)
        self.mean = float(np.mean(train))
        self.scale = max(float(np.std(train)), 1e-8)
        self.network = self._build()
        context, horizon = self.candidate["context_length"], self.horizon
        values = torch.tensor((train - self.mean) / self.scale, dtype=torch.float32)
        stride = int(self.settings.get("training_stride", 1))

        class Windows(Dataset):
            starts = range(0, len(values) - context - horizon + 1, stride)

            def __len__(self):
                return len(self.starts)

            def __getitem__(self, index):
                start = self.starts[index]
                boundary = start + context
                return values[start:boundary, None], values[boundary:boundary + horizon]

        dataset = Windows()
        if not len(dataset):
            raise ValueError("Dados de ajuste curtos demais para contexto e horizonte")
        loader = DataLoader(dataset, batch_size=int(self.settings.get("batch_size", 64)), shuffle=True,
                            num_workers=0, generator=torch.Generator().manual_seed(seed))
        optimizer = torch.optim.Adam(self.network.parameters(), lr=float(self.settings.get("learning_rate", 1e-3)))
        if validation is None and fixed_epochs is None:
            raise ValueError("Informe validação (parada antecipada) ou fixed_epochs (ajuste final)")
        epochs = int(fixed_epochs) if fixed_epochs is not None else int(self.settings.get("max_epochs", 60))
        patience = int(self.settings.get("patience", 8))
        best_score, best_state, best_epoch, stale = float("inf"), None, 0, 0
        for epoch in range(1, epochs + 1):
            self.network.train()
            loss_sum, count = 0.0, 0
            for inputs, targets in progress(loader, desc=f"Época {epoch}/{epochs}", unit="lote", leave=False):
                optimizer.zero_grad(set_to_none=True)
                loss = self._loss(self.network(inputs.to(self.device)), targets.to(self.device))
                if not torch.isfinite(loss):
                    raise ValueError("Perda não finita no treinamento da LSTM")
                loss.backward()
                nn.utils.clip_grad_norm_(self.network.parameters(), 1.0)
                optimizer.step()
                loss_sum += loss.item() * len(inputs)
                count += len(inputs)
            train_loss = loss_sum / count * self.scale
            if validation is not None:
                score = self._validation_mae(validation)
                if score < best_score:
                    best_score, best_epoch, stale = score, epoch, 0
                    best_state = copy.deepcopy(self.network.state_dict())
                else:
                    stale += 1
                status(f"  Época {epoch}/{epochs}: perda={train_loss:.4f}; MAE val={score:.4f}; "
                       f"melhor={best_epoch}; paciência={stale}/{patience}")
                if stale >= patience:
                    break
            else:
                status(f"  Ajuste final {epoch}/{epochs}: perda={train_loss:.4f}")
        if validation is not None:
            if best_state is None:
                raise ValueError("Nenhum escore de validação finito")
            self.network.load_state_dict(best_state)
        else:
            best_epoch = epochs
        self.metadata.update(epochs=best_epoch, normalization_mean=self.mean, normalization_scale=self.scale)

    def _validation_mae(self, task):
        idx = np.asarray(self.horizons) - 1
        point = self.predict(task.histories).point
        mask = task.observed[:, idx]
        return float(np.abs(task.targets[:, idx] - point[:, idx])[mask].mean())

    # ------------------------------------------------------------ predict
    def predict(self, histories):
        torch, _ = _torch()
        context = self._check_context(histories)
        values = np.stack([(h[-context:] - self.mean) / self.scale for h in histories])
        batch = int(self.settings.get("batch_size", 64))
        self.network.eval()
        outputs = []
        with torch.inference_mode():
            for start in range(0, len(values), batch):
                inputs = torch.tensor(values[start:start + batch, :, None], dtype=torch.float32, device=self.device)
                outputs.append(self.network(inputs).cpu().numpy())
        raw = np.concatenate(outputs) * self.scale + self.mean
        if self.loss == "mae":
            return Forecast(raw)
        quantiles = np.sort(raw.reshape(len(raw), self.horizon, len(self.levels)), axis=-1)
        return Forecast(quantiles[:, :, self.levels.index(0.5)].copy(), quantiles)

    def save(self, path):
        torch, _ = _torch()
        torch.save({"state_dict": self.network.state_dict(), "metadata": self.metadata},
                   path.with_suffix(".pt"))

"""Teste anti-vazamento da previsão do tempo (rodar depois do ingest_previsao.py).

Alterar previsões que ainda não tinham sido publicadas em t não pode mudar os atributos
de t; alterar previsões já publicadas tem que mudar.

    uv run python teste_vazamento_previsao.py
"""

import numpy as np
import pandas as pd

from features import COL_TEMPO, atributos_previsao, carregar_previsao_clima

prev, _ = carregar_previsao_clima()
base = atributos_previsao(prev).set_index(COL_TEMPO)
rng = np.random.default_rng(1)
HORAS_TESTE = ["2024-06-10 13:00", "2025-03-01 00:00", "2025-11-20 21:00"]  # com previsão
for t in pd.to_datetime(HORAS_TESTE):
    mexido = prev.copy()
    for col in mexido.columns:
        n = int(col.rsplit("_d", 1)[1])
        emitida = mexido.index - pd.Timedelta(hours=24 * n)  # hora de emissão de cada valor
        futuro = emitida > t - pd.Timedelta(hours=24)  # ainda não publicado em t
        mexido.loc[futuro, col] = rng.normal(0, 1000, futuro.sum())
    novo = atributos_previsao(mexido).set_index(COL_TEMPO)
    pd.testing.assert_series_equal(base.loc[t], novo.loc[t])
    # e mexer no que JÁ era conhecido muda (o teste não é vazio)
    mexido2 = prev.copy()
    mexido2.loc[t + pd.Timedelta(hours=10), mexido2.columns] += 500
    assert not atributos_previsao(mexido2).set_index(COL_TEMPO).loc[t].equals(base.loc[t])
print("sem vazamento: OK")

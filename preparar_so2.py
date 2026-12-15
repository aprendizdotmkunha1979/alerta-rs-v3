"""Transforma data/externo/candiota_monitorar.csv na entrada do validar_so2.py.

    uv run python preparar_so2.py && uv run python validar_so2.py

Regras fixadas em 15/12/2026, antes de comparar qualquer SO2 com o risco previsto:
    * só a Estação Seival: a Candiota/Aeroporto tem 96 horas, poucas para comparar;
    * só medições com cd_flag "V" (Válido); "Suspeito" e "Insuficiente % de dados" saem;
    * fuso: o MMA não informa. O ozônio sobe e desce com o sol e o calor, então o ciclo diário
      dele é comparado com o da temperatura de Candiota (hora local). Defasagem perto de 0h =
      hora local; perto de 3h = UTC, e aí as horas são corrigidas. Fora disso, para.
      O SO2 não participa dessa decisão;
    * unidade: assumida µg/m³. Não afeta os critérios, que só comparam SO2 com SO2.
"""

import numpy as np
import pandas as pd

from config import COL_TEMPO, DATASET_PATH
from ingest_so2 import SAIDA as ORIGEM
from validar_so2 import ENTRADA

ESTACAO = "Estação Seival"
FLAG_VALIDA = "V"
UTC_MENOS_LOCAL_H = 3
TOLERANCIA_H = 1.25


def hora_do_pico(tempos: pd.Series, valores: pd.Series) -> float:
    """Hora do máximo do ciclo diário médio (primeiro harmônico, menos sensível a ruído)."""
    ciclo = valores.groupby(tempos.dt.hour).mean().reindex(range(24)).interpolate()
    angulo = np.angle(np.sum(ciclo.to_numpy() * np.exp(2j * np.pi * np.arange(24) / 24)))
    return float(angulo * 24 / (2 * np.pi)) % 24


def correcao_de_fuso(pico_ozonio: float, pico_temperatura: float) -> int:
    """Horas a subtrair para chegar à hora local."""
    defasagem = (pico_ozonio - pico_temperatura + 12) % 24 - 12
    print(
        f"Pico do ciclo diário: ozônio {pico_ozonio:.1f}h, temperatura {pico_temperatura:.1f}h "
        f"(defasagem {defasagem:+.1f}h)"
    )
    for correcao in (0, UTC_MENOS_LOCAL_H):
        if abs(defasagem - correcao) <= TOLERANCIA_H:
            return correcao
    raise SystemExit("O fuso não ficou claro: não gere a comparação antes de resolver isso.")


def executar() -> None:
    dados = pd.read_csv(ORIGEM, sep=";", dtype=str)
    dados = dados[(dados["no_estacao"] == ESTACAO) & (dados["cd_flag"] == FLAG_VALIDA)].copy()
    dados["din_instante"] = pd.to_datetime(dados["dh_medicao"], format="ISO8601")
    dados["valor"] = pd.to_numeric(
        dados["nu_concentracao"].str.replace(",", ".", regex=False), errors="coerce"
    )
    print(f"{ESTACAO}: {dados[['nu_latitude', 'nu_longitude']].drop_duplicates().to_numpy()}")

    ozonio = dados[dados["cd_normalizado"] == "O3"]
    clima = pd.read_csv(
        DATASET_PATH, usecols=[COL_TEMPO, "rs_temp_media_c"], parse_dates=[COL_TEMPO]
    )
    clima = clima[
        clima[COL_TEMPO].between(ozonio["din_instante"].min(), ozonio["din_instante"].max())
    ]
    correcao = correcao_de_fuso(
        hora_do_pico(ozonio["din_instante"], ozonio["valor"]),
        hora_do_pico(clima[COL_TEMPO], clima["rs_temp_media_c"]),
    )
    print("Horas em UTC: corrigidas para a hora local." if correcao else "Horas já locais.")

    so2 = dados[dados["cd_normalizado"] == "SO2"].copy()
    so2["din_instante"] -= pd.Timedelta(hours=correcao)
    so2 = so2.rename(columns={"no_estacao": "estacao", "valor": "so2_ug_m3"})
    repetidas = int(so2["din_instante"].dt.floor("h").duplicated().sum())
    so2 = so2.sort_values("din_instante")[["din_instante", "estacao", "so2_ug_m3"]]
    so2.to_csv(ENTRADA, sep=";", index=False)
    print(f"{len(so2)} horas válidas de SO2 ({repetidas} repetidas) salvas em {ENTRADA}")


if __name__ == "__main__":
    executar()

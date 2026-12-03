"""Estágio 1c — Previsão do tempo JÁ EMITIDA (Open-Meteo Previous Runs API).

Para cada hora τ, `<variavel>_previous_dayN` é o valor que o modelo meteorológico
previa N x 24h antes de τ. Isso permite treinar com a previsão como ela era conhecida
na época, sem usar o tempo que de fato ocorreu (ver a regra em config.py e em
`features.atributos_previsao`).

Grava data/raw/previsao_clima_rs/previsao_<polo>.csv (uma pasta própria, para não se
misturar ao clima observado de data/raw/clima_rs/). Inclui os próximos 2 dias: a
previsão para amanhã emitida até ontem já existe hoje.

    uv run python ingest_previsao.py
"""

from datetime import date, timedelta

import pandas as pd
import requests

from config import (
    FUSO,
    INICIO_PREVISAO,
    OFFSETS_PREVISAO_DIAS,
    OPEN_METEO_PREVIOUS_RUNS,
    POLOS_PREVISAO,
    RAW_DIR,
    VARIAVEIS_PREVISAO,
)
from ingest import atualizar_manifesto, registro_manifesto

PASTA = RAW_DIR / "previsao_clima_rs"
DIAS_A_FRENTE = 2  # até depois de amanhã: cobre t+48h para a previsão do app


def colunas_api() -> list[str]:
    return [f"{v}_previous_day{n}" for v in VARIAVEIS_PREVISAO for n in OFFSETS_PREVISAO_DIAS]


def blocos_anuais(inicio: date, fim: date) -> list[tuple[date, date]]:
    """Divide o período em blocos de até um ano (respostas menores, menos timeouts)."""
    blocos, atual = [], inicio
    while atual <= fim:
        fim_bloco = min(date(atual.year, 12, 31), fim)
        blocos.append((atual, fim_bloco))
        atual = fim_bloco + timedelta(days=1)
    return blocos


def baixar_polo(nome: str, info: dict, inicio: date, fim: date) -> tuple[pd.DataFrame, str]:
    partes, url = [], ""
    for ini_bloco, fim_bloco in blocos_anuais(inicio, fim):
        params = {
            "latitude": info["lat"],
            "longitude": info["lon"],
            "hourly": ",".join(colunas_api()),
            "timezone": FUSO,
            "start_date": ini_bloco.isoformat(),
            "end_date": fim_bloco.isoformat(),
        }
        resposta = requests.get(OPEN_METEO_PREVIOUS_RUNS, params=params, timeout=180)
        resposta.raise_for_status()
        url = resposta.url
        partes.append(pd.DataFrame(resposta.json()["hourly"]))
    df = pd.concat(partes, ignore_index=True).drop_duplicates("time")
    df["polo"] = nome
    df["tipo_polo"] = info["tipo"]
    return df, url


def baixar_previsoes() -> None:
    PASTA.mkdir(parents=True, exist_ok=True)
    inicio = date.fromisoformat(INICIO_PREVISAO)
    fim = date.today() + timedelta(days=DIAS_A_FRENTE)

    entradas = []
    for nome, info in POLOS_PREVISAO.items():
        print(f"Coletando previsões já emitidas para {nome.upper()} ({inicio} a {fim})...")
        df, url = baixar_polo(nome, info, inicio, fim)
        vazias = [c for c in colunas_api() if c not in df or df[c].isna().all()]
        if vazias:
            print(f"  [Aviso] colunas sem dado: {vazias}")
        caminho = PASTA / f"previsao_{nome}.csv"
        df.to_csv(caminho, sep=";", index=False)
        print(f"  -> {caminho} ({len(df)} horas)")
        entradas.append(
            registro_manifesto(
                "previsao_clima_rs",
                caminho,
                url,
                polo=nome,
                periodo=[str(inicio), str(fim)],
                registros=len(df),
            )
        )

    atualizar_manifesto(
        ["previsao_clima_rs"], entradas, "Open-Meteo Previous Runs API (previsões já emitidas)"
    )


if __name__ == "__main__":
    baixar_previsoes()

"""Estágio 1b — Coleta hidrológica (EAR/ENA do ONS) e climática OBSERVADA (Open-Meteo, RS).

Clima em duas partes, na mesma pasta data/raw/clima_rs/:
    clima_horario_<polo>.csv -> arquivo histórico (reanálise), até hoje - 5 dias;
    clima_recente_<polo>.csv -> API de previsão do Open-Meteo, só as horas entre o fim do
                                histórico e a hora atual (nenhuma hora futura). Serve para a
                                grade do dataset chegar até hoje.

A previsão do tempo (horas futuras, como era conhecida na época) fica em outro script:
`ingest_previsao.py`.
"""

from datetime import UTC, datetime, timedelta

import pandas as pd
import requests

from config import (
    DATA_INICIO,
    DATASETS_ONS_HIDRO,
    FUSO,
    OPEN_METEO_ARCHIVE,
    POLOS_RS,
    RAW_DIR,
    VARIAVEIS_CLIMA,
)
from ingest import atualizar_manifesto, coletar_datasets_ons, registro_manifesto

# API de previsão do Open-Meteo: devolve também os últimos dias (past_days)
OPEN_METEO_FORECAST = "https://api.open-meteo.com/v1/forecast"
DIAS_RECENTES = 10  # cobre com folga o atraso de ~5 dias do arquivo histórico


def baixar_hidrologia_ons() -> None:
    """EAR e ENA diárias do Subsistema Sul (reaproveita o cliente CKAN de ingest.py)."""
    entradas = coletar_datasets_ons(DATASETS_ONS_HIDRO)
    atualizar_manifesto(
        list(DATASETS_ONS_HIDRO), entradas, "Portal Dados Abertos ONS (dados.ons.org.br)"
    )


def baixar_clima_historico_rs() -> None:
    """Série horária de temperatura, umidade, vento e pressão em Candiota e Canoas."""
    clima_dir = RAW_DIR / "clima_rs"
    clima_dir.mkdir(parents=True, exist_ok=True)
    # O arquivo histórico do Open-Meteo tem alguns dias de atraso; evita cauda vazia.
    data_fim = (datetime.now(UTC) - timedelta(days=5)).strftime("%Y-%m-%d")

    entradas = []
    for cidade, coords in POLOS_RS.items():
        print(f"Coletando série meteorológica horária de {cidade.upper()}...")
        params = {
            "latitude": coords["lat"],
            "longitude": coords["lon"],
            "start_date": DATA_INICIO,
            "end_date": data_fim,
            "hourly": ",".join(VARIAVEIS_CLIMA),
            "timezone": FUSO,
        }
        resposta = requests.get(OPEN_METEO_ARCHIVE, params=params, timeout=120)
        resposta.raise_for_status()

        df = pd.DataFrame(resposta.json()["hourly"])
        df["polo_rs"] = cidade
        caminho = clima_dir / f"clima_horario_{cidade}.csv"
        df.to_csv(caminho, sep=";", index=False)
        print(f"  -> {caminho} ({len(df)} registros, até {data_fim})")

        entradas.append(
            registro_manifesto(
                "clima_rs",
                caminho,
                resposta.url,
                polo=cidade,
                periodo=[DATA_INICIO, data_fim],
                registros=len(df),
            )
        )

    atualizar_manifesto(["clima_rs"], entradas, "Open-Meteo Historical Weather API")


def baixar_clima_recente_rs() -> None:
    """Completa o clima do fim do arquivo histórico até a hora atual (sem horas futuras)."""
    clima_dir = RAW_DIR / "clima_rs"
    agora = pd.Timestamp.now(tz=FUSO).tz_localize(None).floor("h")

    entradas = []
    for cidade, coords in POLOS_RS.items():
        historico = clima_dir / f"clima_horario_{cidade}.csv"
        if not historico.exists():
            print(f"  [Aviso] {historico} não existe: rode o histórico antes.")
            continue
        hist = pd.read_csv(historico, sep=";")
        validas = hist.dropna(subset=list(VARIAVEIS_CLIMA), how="all")
        fim_hist = pd.to_datetime(validas["time"]).max()

        print(f"Coletando clima recente de {cidade.upper()} (após {fim_hist})...")
        params = {
            "latitude": coords["lat"],
            "longitude": coords["lon"],
            "hourly": ",".join(VARIAVEIS_CLIMA),
            "timezone": FUSO,
            "past_days": DIAS_RECENTES,
            "forecast_days": 1,
        }
        resposta = requests.get(OPEN_METEO_FORECAST, params=params, timeout=120)
        resposta.raise_for_status()

        df = pd.DataFrame(resposta.json()["hourly"])
        tempo = pd.to_datetime(df["time"])
        df = df[(tempo > fim_hist) & (tempo <= agora)].copy()  # só o buraco, sem futuro
        df["polo_rs"] = cidade
        caminho = clima_dir / f"clima_recente_{cidade}.csv"
        df.to_csv(caminho, sep=";", index=False)
        periodo = [str(df["time"].min()), str(df["time"].max())] if len(df) else [None, None]
        print(f"  -> {caminho} ({len(df)} horas, {periodo[0]} a {periodo[1]})")

        entradas.append(
            registro_manifesto(
                "clima_rs_recente",
                caminho,
                resposta.url,
                polo=cidade,
                periodo=periodo,
                registros=len(df),
            )
        )

    if entradas:
        atualizar_manifesto(
            ["clima_rs_recente"], entradas, "Open-Meteo Forecast API (somente horas passadas)"
        )


if __name__ == "__main__":
    baixar_hidrologia_ons()
    baixar_clima_historico_rs()
    baixar_clima_recente_rs()
    print("\nColeta complementar (EAR, ENA e Clima RS) concluída.")

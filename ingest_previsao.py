"""Estágio 1c — Previsão do tempo JÁ EMITIDA (Open-Meteo Previous Runs API).

Para cada hora τ, `<variavel>_previous_dayN` é o valor que o modelo meteorológico
previa N x 24h antes de τ. Isso permite treinar com a previsão como ela era conhecida
na época, sem usar o tempo que de fato ocorreu (ver a regra em config.py e em
`features.atributos_previsao`).

Grava data/raw/previsao_clima_rs/previsao_<polo>.csv (uma pasta própria, para não se
misturar ao clima observado de data/raw/clima_rs/). Inclui os próximos 2 dias: a
previsão para amanhã emitida até ontem já existe hoje.

Download em blocos MENSAIS, com retentativas. Cada mês fica salvo em
data/raw/previsao_clima_rs/blocos/; meses já fechados não são baixados de novo, a não
ser que falte alguma variável pedida em VARIAVEIS_PREVISAO (ex.: wind_speed_10m, que
entrou em 14/12 para a dispersão prevista). Se a coleta cair no meio, rode de novo: ela
continua de onde parou. (Até 11/12 eram blocos anuais, que estouravam o tempo de
resposta da API.)

    uv run python ingest_previsao.py
"""

import time
from datetime import date, timedelta
from pathlib import Path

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
PASTA_BLOCOS = PASTA / "blocos"  # subpasta: o features.py só lê previsao_*.csv da PASTA
DIAS_A_FRENTE = 2  # até depois de amanhã: cobre t+48h para a previsão do app
TENTATIVAS = 4
TIMEOUT_S = (30, 300)  # (conectar, ler)
PAUSA_ENTRE_PEDIDOS_S = 1.0  # gentileza com a API gratuita


def colunas_api() -> list[str]:
    return [f"{v}_previous_day{n}" for v in VARIAVEIS_PREVISAO for n in OFFSETS_PREVISAO_DIAS]


def blocos_mensais(inicio: date, fim: date) -> list[tuple[date, date]]:
    """Divide o período em blocos de até um mês (respostas pequenas, sem timeout)."""
    blocos, atual = [], inicio
    while atual <= fim:
        proximo_mes = date(atual.year + atual.month // 12, atual.month % 12 + 1, 1)
        fim_bloco = min(proximo_mes - timedelta(days=1), fim)
        blocos.append((atual, fim_bloco))
        atual = fim_bloco + timedelta(days=1)
    return blocos


def arquivo_bloco(nome: str, ini: date) -> Path:
    return PASTA_BLOCOS / f"{nome}_{ini:%Y-%m}.csv"


def bloco_fechado(ini: date, fim_bloco: date, hoje: date) -> bool:
    """Mês inteiro já passado (com folga de 3 dias para a rodada de 3 dias antes)."""
    ultimo_dia_mes = date(ini.year + ini.month // 12, ini.month % 12 + 1, 1) - timedelta(days=1)
    return fim_bloco == ultimo_dia_mes and fim_bloco + timedelta(days=3) < hoje


def bloco_salvo_completo(caminho: Path) -> pd.DataFrame | None:
    """Bloco já baixado com todas as colunas pedidas hoje (None = baixar de novo)."""
    salvo = pd.read_csv(caminho, sep=";")
    return salvo if set(colunas_api()) <= set(salvo.columns) else None


def pedir(params: dict) -> requests.Response:
    """GET com retentativas e espera crescente (timeout, 429 e erros 5xx)."""
    for tentativa in range(1, TENTATIVAS + 1):
        try:
            resposta = requests.get(OPEN_METEO_PREVIOUS_RUNS, params=params, timeout=TIMEOUT_S)
            if resposta.status_code == 429 or resposta.status_code >= 500:
                resposta.raise_for_status()
            if resposta.status_code >= 400:
                # Erro do pedido (ex.: data fora do arquivo): repetir não adianta
                msg = f"Open-Meteo recusou o pedido ({resposta.status_code}): {resposta.text[:300]}"
                raise RuntimeError(msg)
            return resposta
        except (requests.exceptions.RequestException, TimeoutError) as erro:
            if tentativa == TENTATIVAS:
                raise
            espera = 10 * tentativa
            print(
                f"    [Aviso] {type(erro).__name__}; nova tentativa em {espera}s "
                f"({tentativa}/{TENTATIVAS})"
            )
            time.sleep(espera)
    raise RuntimeError("inalcançável")


def baixar_polo(nome: str, info: dict, inicio: date, fim: date) -> tuple[pd.DataFrame, str]:
    PASTA_BLOCOS.mkdir(parents=True, exist_ok=True)
    hoje = date.today()
    blocos = blocos_mensais(inicio, fim)
    partes, url, baixados = [], OPEN_METEO_PREVIOUS_RUNS, 0
    for i, (ini_bloco, fim_bloco) in enumerate(blocos, start=1):
        caminho = arquivo_bloco(nome, ini_bloco)
        if caminho.exists() and bloco_fechado(ini_bloco, fim_bloco, hoje):
            salvo = bloco_salvo_completo(caminho)
            if salvo is not None:
                partes.append(salvo)
                continue
        print(f"  {nome}: {ini_bloco:%m/%Y} ({i}/{len(blocos)})...", flush=True)
        params = {
            "latitude": info["lat"],
            "longitude": info["lon"],
            "hourly": ",".join(colunas_api()),
            "timezone": FUSO,
            "start_date": ini_bloco.isoformat(),
            "end_date": fim_bloco.isoformat(),
        }
        resposta = pedir(params)
        url = resposta.url
        parte = pd.DataFrame(resposta.json()["hourly"])
        parte.to_csv(caminho, sep=";", index=False)
        partes.append(parte)
        baixados += 1
        time.sleep(PAUSA_ENTRE_PEDIDOS_S)
    print(f"  {nome}: {baixados} meses baixados, {len(blocos) - baixados} já estavam salvos")
    df = pd.concat(partes, ignore_index=True).drop_duplicates("time").sort_values("time")
    df["polo"] = nome
    df["tipo_polo"] = info["tipo"]
    return df.reset_index(drop=True), url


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

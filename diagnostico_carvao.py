"""As outras usinas a carvão do Sul trazem exemplos novos para treinar? (só imprime)

    uv run python diagnostico_carvao.py

Para cada usina a carvão do Subsistema Sul, conta os inícios de período crítico (média de 24h
acima do percentil 75 da própria usina) e quantos acontecem longe dos de Candiota.

Regras fixadas em 15/12/2026, antes de rodar:
    * só o período de treino: o teste não é lido;
    * início "novo" = a mais de HORIZONTE_H horas de qualquer início de Candiota;
    * vale treinar com as outras usinas se elas somarem pelo menos MIN_INICIOS_NOVOS inícios
      novos. Inícios de usinas diferentes a menos de HORIZONTE_H um do outro contam como um.
Início novo não garante ganho: a usina pode gerar por contrato, e não pelos mesmos motivos.
"""

import pandas as pd

from config import (
    CODIGOS_SUBSISTEMA_SUL,
    COL_TEMPO,
    DATASET_PATH,
    GERACAO_DESLIGADA_MW,
    HORIZONTE_H,
    JANELA_ESTADO_H,
    PERCENTIL_ALVO,
    RAW_DIR,
    USINAS_ALVO,
)
from features import consolidar_rs_fossil

MIN_INICIOS_NOVOS = 30
COLUNAS = ["din_instante", "id_subsistema", "id_estado", "nom_tipocombustivel"]
COLUNAS += ["nom_usina", "val_geracao"]
FOLGA = pd.Timedelta(hours=HORIZONTE_H)


def carregar_carvao(fim: pd.Timestamp) -> pd.DataFrame:
    partes = []
    for arquivo in sorted((RAW_DIR / "geracao_horaria").glob("*.csv")):
        df = pd.read_csv(arquivo, sep=";", usecols=COLUNAS)
        sul = df["id_subsistema"].astype(str).str.strip().isin(CODIGOS_SUBSISTEMA_SUL)
        carvao = df["nom_tipocombustivel"].astype(str).str.upper().str.contains("CARV")
        partes.append(df[sul & carvao])
    dados = pd.concat(partes, ignore_index=True)
    dados[COL_TEMPO] = pd.to_datetime(dados["din_instante"]).dt.floor("h")
    dados["usina"] = dados["nom_usina"].astype(str).str.strip().str.upper()
    dados["uf"] = dados["id_estado"].astype(str).str.strip()
    return dados.loc[dados[COL_TEMPO] <= fim, [COL_TEMPO, "usina", "uf", "val_geracao"]]


def inicios(serie: pd.Series) -> tuple[pd.DatetimeIndex, float]:
    """Horas em que a média de 24h passa do percentil 75 da própria série."""
    limiar = float(serie.quantile(PERCENTIL_ALVO))
    if limiar <= GERACAO_DESLIGADA_MW:
        return pd.DatetimeIndex([]), limiar
    media = serie.rolling(JANELA_ESTADO_H, min_periods=JANELA_ESTADO_H).mean()
    critico, antes = media > limiar, media.shift(1)
    return serie.index[critico & antes.notna() & (antes <= limiar)], limiar


def longe_de(eventos: pd.DatetimeIndex, referencia: pd.DatetimeIndex) -> pd.DatetimeIndex:
    return pd.DatetimeIndex([t for t in eventos if not (abs(referencia - t) <= FOLGA).any()])


def agrupar(eventos: list[pd.Timestamp]) -> int:
    """Conta inícios, juntando os que estão a menos de HORIZONTE_H do anterior."""
    tempos = pd.Series(sorted(eventos))
    return int((tempos.diff() > FOLGA).sum()) + 1 if len(tempos) else 0


def executar() -> int:
    base = pd.read_csv(DATASET_PATH, usecols=[COL_TEMPO, "conjunto"], parse_dates=[COL_TEMPO])
    fim = base.loc[base["conjunto"] == "treino", COL_TEMPO].max()
    dados = carregar_carvao(fim)
    eh_alvo = dados["usina"].str.contains("|".join(USINAS_ALVO)) & (dados["uf"] == "RS")
    referencia, limiar = inicios(consolidar_rs_fossil(dados[eh_alvo])[0])
    print(f"Período de treino: até {fim:%d/%m/%Y %Hh}")
    print(
        f"Candiota (as duas somadas, o alvo atual): {len(referencia)} inícios, "
        f"limiar {limiar:.0f} MW\n"
    )

    linhas, novos_fora = [], []
    for (uf, usina), grupo in dados.groupby(["uf", "usina"]):
        serie = consolidar_rs_fossil(grupo)[0]
        eventos, corte = inicios(serie)
        novos = longe_de(eventos, referencia)
        do_alvo = bool(eh_alvo[grupo.index].any())
        if not do_alvo:
            novos_fora += list(novos)
        linhas.append(
            {
                "usina": usina,
                "uf": uf,
                "media_mw": round(serie.mean(), 1),
                "desligada_%": round((serie <= GERACAO_DESLIGADA_MW).mean() * 100),
                "limiar_mw": round(corte, 1),
                "inicios": len(eventos),
                "novos": len(novos),
                "faz_parte_do_alvo": "sim" if do_alvo else "não",
            }
        )
    print(pd.DataFrame(linhas).to_string(index=False))

    total = agrupar(novos_fora)
    decisao = "VALE testar" if total >= MIN_INICIOS_NOVOS else "NÃO vale: poucos exemplos novos"
    print(
        f"\nInícios novos fora do alvo, sem repetição entre usinas: {total} "
        f"(mínimo combinado: {MIN_INICIOS_NOVOS}) -> {decisao}"
    )
    return total


if __name__ == "__main__":
    executar()

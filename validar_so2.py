"""Validação externa: o SO2 medido em Candiota foi maior quando o risco previsto era alto?

Compara o risco de concentração (o mesmo que a UBS vê) com o SO2 horário das estações
automáticas de Candiota. O SO2 não entra no treino, no limiar nem em nenhum parâmetro.

Entrada: data/externo/so2_candiota.csv (separador ";"), uma linha por hora e estação:
    din_instante;estacao;so2_ug_m3        (hora local; vazio = sem medição válida)

Protocolo fixado em 15/12/2026, ANTES de ver qualquer dado de SO2:
    * uma previsão por dia, a das 00h, com o que se sabia nessa hora;
    * resultado: maior SO2 horário, entre as estações, nas 48h seguintes;
    * só entram janelas com pelo menos MIN_HORAS_VALIDAS horas medidas;
    * critério 1: mediana no risco alto maior que no baixo, com o intervalo de 90% da
      diferença acima de zero;
    * critério 2: o mesmo, alto contra moderado (mostra se a dispersão acrescenta algo).
Se um critério falhar, o resultado é registrado assim mesmo: nada é ajustado para passar.

    uv run python validar_so2.py
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from app_logica import (
    COL_DISP_0A24,
    COL_DISP_24A48,
    DISP_SEM_PREVISAO,
    NIVEL_ALERTA,
    NIVEL_CRITICO,
    NIVEL_NORMAL,
    carregar_horas,
    carregar_modelo,
    classificar_dispersao,
    nivel_exposicao,
    prever,
)
from config import (
    ARTIFACTS_DIR,
    BOOTSTRAP_BLOCO_DIAS,
    BOOTSTRAP_NIVEL,
    BOOTSTRAP_SORTEIOS,
    COL_ESTADO,
    COL_TEMPO,
    HORIZONTE_H,
    SEMENTE,
)

ENTRADA = Path("data/externo/so2_candiota.csv")
MIN_HORAS_VALIDAS = 36  # das 48 da janela
MIN_DIAS_POR_GRUPO = 10
COMPARACOES = (("alta", "baixa"), ("alta", "moderada"))


def ler_so2(caminho: Path = ENTRADA) -> pd.Series:
    """Maior SO2 entre as estações em cada hora, na grade horária contínua."""
    df = pd.read_csv(caminho, sep=";", parse_dates=["din_instante"])
    df["so2_ug_m3"] = pd.to_numeric(df["so2_ug_m3"], errors="coerce")
    negativos = int((df["so2_ug_m3"] < 0).sum())
    df.loc[df["so2_ug_m3"] < 0, "so2_ug_m3"] = np.nan
    for estacao, grupo in df.groupby("estacao"):
        valores = grupo["so2_ug_m3"]
        print(
            f"  {estacao}: {grupo['din_instante'].min()} a {grupo['din_instante'].max()} | "
            f"{valores.notna().mean():.0%} válidas | mediana {valores.median():.1f} | "
            f"máximo {valores.max():.1f} µg/m³"
        )
    if negativos:
        print(f"  [Aviso] {negativos} valores negativos tratados como vazios.")
    serie = df.groupby(df["din_instante"].dt.floor("h"))["so2_ug_m3"].max()
    return serie.reindex(pd.date_range(serie.index.min(), serie.index.max(), freq="h"))


def maximo_seguinte(so2: pd.Series, horas: int = HORIZONTE_H) -> pd.Series:
    """Maior valor em (t, t + horas]; vazio se houver menos de MIN_HORAS_VALIDAS medições."""
    futuro = so2.reindex(
        pd.date_range(so2.index.min() - pd.Timedelta(hours=1), so2.index.max(), freq="h")
    )
    invertida = futuro.iloc[::-1]
    return invertida.rolling(horas, min_periods=MIN_HORAS_VALIDAS).max().iloc[::-1].shift(-1)


def risco_diario(pacote: dict, horas: pd.DataFrame) -> pd.DataFrame:
    """Risco das 00h de cada dia com previsão do tempo, pelas mesmas regras do app."""
    meia_noite = horas[horas[COL_TEMPO].dt.hour == 0].reset_index(drop=True)
    nivel = np.select(
        [meia_noite[COL_ESTADO] == 1, prever(pacote, meia_noite)["alerta"]],
        [NIVEL_CRITICO, NIVEL_ALERTA],
        default=NIVEL_NORMAL,
    )
    dispersao = classificar_dispersao(meia_noite[COL_DISP_0A24], meia_noite[COL_DISP_24A48])
    saida = pd.DataFrame(
        {
            "dia": meia_noite[COL_TEMPO],
            "nivel": nivel,
            "dispersao": dispersao,
            "risco": nivel_exposicao(pd.Series(nivel), pd.Series(dispersao)),
        }
    )
    return saida[saida["dispersao"] != DISP_SEM_PREVISAO]


def diferenca_medianas(dias: pd.DataFrame, a: str, b: str) -> dict:
    """Mediana(a) - mediana(b) com intervalo por blocos de dias (dias vizinhos se parecem)."""
    va, vb = (dias.loc[dias["risco"] == g, "so2_max_48h"] for g in (a, b))
    saida = {"comparacao": f"{a} x {b}", "dias": [len(va), len(vb)]}
    if min(len(va), len(vb)) < MIN_DIAS_POR_GRUPO:
        return {**saida, "passou": None, "motivo": f"menos de {MIN_DIAS_POR_GRUPO} dias num grupo"}
    rng = np.random.default_rng(SEMENTE)
    bloco = ((dias["dia"] - dias["dia"].min()).dt.days // BOOTSTRAP_BLOCO_DIAS).to_numpy()
    partes = [
        (g.loc[g["risco"] == a, "so2_max_48h"].to_numpy(), g.loc[g["risco"] == b, "so2_max_48h"])
        for _, g in dias.groupby(bloco)
    ]
    sorteios = []
    for _ in range(BOOTSTRAP_SORTEIOS):
        escolha = [partes[i] for i in rng.integers(0, len(partes), len(partes))]
        xa, xb = (np.concatenate([p[k] for p in escolha]) for k in (0, 1))
        if len(xa) and len(xb):
            sorteios.append(np.median(xa) - np.median(xb))
    cauda = (1 - BOOTSTRAP_NIVEL) / 2
    baixo, alto = np.quantile(sorteios, [cauda, 1 - cauda])
    return {
        **saida,
        "diferenca_ug_m3": round(float(va.median() - vb.median()), 1),
        "intervalo": [round(float(baixo), 1), round(float(alto), 1)],
        "passou": bool(baixo > 0),
    }


def executar() -> dict:
    if not ENTRADA.exists():
        raise SystemExit(f"Falta {ENTRADA} (colunas din_instante;estacao;so2_ug_m3).")
    print("SO2 por estação:")
    so2 = ler_so2()
    horas = pd.concat(carregar_horas(), ignore_index=True)
    dias = risco_diario(carregar_modelo(), horas)
    dias["so2_max_48h"] = dias["dia"].map(maximo_seguinte(so2))
    dias = dias.dropna(subset=["so2_max_48h"]).reset_index(drop=True)
    if dias.empty:
        raise SystemExit("Nenhum dia tem previsão do tempo (2024 em diante) e SO2 válido juntos.")

    print(
        f"\n{len(dias)} dias comparados, de {dias['dia'].min():%d/%m/%Y} a "
        f"{dias['dia'].max():%d/%m/%Y}. Maior SO2 horário em 48h (µg/m³):"
    )
    resumo = dias.groupby("risco")["so2_max_48h"].describe(percentiles=[0.5, 0.9]).round(1)
    print(resumo[["count", "50%", "90%", "max"]].to_string())
    print("\nMediana por despacho e dispersão:")
    emitindo = (
        dias["nivel"].isin([NIVEL_CRITICO, NIVEL_ALERTA]).map({True: "alto", False: "normal"})
    )
    cruzada = dias.groupby([emitindo.rename("despacho"), "dispersao"])["so2_max_48h"]
    print(cruzada.agg(["size", "median"]).round(1).to_string())
    # Chaminé alta: o pico no solo pode vir de manhã, quando a inversão se desfaz, e não à noite
    por_hora = so2.groupby(so2.index.hour).mean()
    print(f"\nHora do dia com maior SO2 médio: {por_hora.idxmax()}h")

    testes = [diferenca_medianas(dias, a, b) for a, b in COMPARACOES]
    for t in testes:
        situacao = {True: "PASSOU", False: "NÃO PASSOU", None: "SEM DADOS"}[t["passou"]]
        print(f"{t['comparacao']}: {situacao} {t}")
    ARTIFACTS_DIR.mkdir(exist_ok=True)
    dias.to_csv(ARTIFACTS_DIR / "validacao_so2_dias.csv", index=False)
    resultado = {"dias": len(dias), "hora_pico": int(por_hora.idxmax()), "criterios": testes}
    (ARTIFACTS_DIR / "validacao_so2.json").write_text(
        json.dumps(resultado, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return resultado


if __name__ == "__main__":
    executar()

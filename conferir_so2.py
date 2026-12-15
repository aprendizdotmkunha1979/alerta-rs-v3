"""Checagens do resultado do validar_so2.py, feitas DEPOIS de ver o resultado (15/12/2026).

    uv run python conferir_so2.py

Não mudam os critérios nem os parâmetros: só mostram se o resultado tem outra explicação.
    1. A estação aparece com duas coordenadas. O resultado se repete em cada local?
    2. A estação do ano pode explicar a diferença? Compara dias de risco diferente dentro do
       mesmo mês.
    3. A que horas o SO2 sobe nos dias de risco alto? (a orientação à UBS depende disso)
"""

import pandas as pd

from config import ARTIFACTS_DIR
from ingest_so2 import SAIDA as ORIGEM
from preparar_so2 import ESTACAO, FLAG_VALIDA
from validar_so2 import COMPARACOES, diferenca_medianas, ler_so2

MIN_DIAS_NO_MES = 3


def local_por_dia() -> pd.Series:
    """Coordenada da estação em cada dia (a mais frequente)."""
    dados = pd.read_csv(ORIGEM, sep=";", dtype=str)
    filtro = (dados["no_estacao"] == ESTACAO) & (dados["cd_flag"] == FLAG_VALIDA)
    dados = dados[filtro & (dados["cd_normalizado"] == "SO2")]
    dia = pd.to_datetime(dados["dh_medicao"], format="ISO8601").dt.normalize()
    return (
        (dados["nu_latitude"] + ", " + dados["nu_longitude"])
        .groupby(dia)
        .agg(lambda s: s.mode().iloc[0])
    )


def dentro_do_mes(dias: pd.DataFrame, a: str, b: str) -> str:
    """Em quantos meses a mediana de `a` foi maior que a de `b`."""
    maiores = comparados = 0
    for _, mes in dias.groupby(dias["dia"].dt.to_period("M")):
        va, vb = (mes.loc[mes["risco"] == g, "so2_max_48h"] for g in (a, b))
        if min(len(va), len(vb)) >= MIN_DIAS_NO_MES:
            comparados += 1
            maiores += int(va.median() > vb.median())
    return f"{maiores} de {comparados} meses"


def executar() -> None:
    dias = pd.read_csv(ARTIFACTS_DIR / "validacao_so2_dias.csv", parse_dates=["dia"])
    dias["local"] = dias["dia"].map(local_por_dia())

    print("\n1. Por local da estação")
    for local, grupo in dias.groupby("local"):
        print(
            f"  {local}: {len(grupo)} dias, {grupo['dia'].min():%d/%m/%Y} a "
            f"{grupo['dia'].max():%d/%m/%Y}"
        )
        print("    medianas:", grupo.groupby("risco")["so2_max_48h"].median().round(1).to_dict())
        for a, b in COMPARACOES:
            print("   ", diferenca_medianas(grupo.reset_index(drop=True), a, b))

    print("\n2. Dentro do mesmo mês, o risco alto teve mediana maior em:")
    for a, b in COMPARACOES:
        print(f"  {a} x {b}: {dentro_do_mes(dias, a, b)}")

    print("\n3. SO2 médio por hora do dia (µg/m³), pelo risco previsto às 00h do mesmo dia")
    print("SO2 por estação:")
    so2 = ler_so2()
    tabela = pd.DataFrame({"so2": so2, "hora": so2.index.hour})
    tabela["risco"] = so2.index.normalize().map(dias.set_index("dia")["risco"])
    print(tabela.pivot_table(index="hora", columns="risco", values="so2").round(1).to_string())


if __name__ == "__main__":
    executar()

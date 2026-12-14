"""Diagnóstico: vale separar o alerta por polo (Candiota × Canoas)?

Lista as usinas fósseis do RS e conta quantos períodos críticos cada polo teria, no treino
e no teste, com a mesma definição do produto (média de 24h acima do percentil 75 do
treino). Não muda nenhum arquivo do pipeline: só imprime.

Aproximação: horas sem dado contam como 0 (o features.py trata vazios usina a usina).
Para contar eventos isso basta.

    uv run python diagnostico_polos.py
"""

import pandas as pd

from config import (
    CODIGOS_SUBSISTEMA_SUL,
    FRACAO_TREINO,
    JANELA_ESTADO_H,
    PERCENTIL_ALVO,
    RAW_DIR,
)

# Palavras no nome da usina -> polo. Ajuste se aparecer usina em "outros".
POLOS = {
    "candiota": ("CANDIOTA", "PAMPA SUL", "MEDICI", "MÉDICI"),
    "canoas": ("CANOAS", "SEPE", "SEPÉ"),
    "uruguaiana": ("URUGUAIANA",),
}
NAO_FOSSEIS = {"Eólica", "Fotovoltaica", "Hidráulica", "Biomassa", "Nuclear"}


def polo_de(usina: str) -> str:
    nome = usina.upper()
    return next((p for p, chaves in POLOS.items() if any(c in nome for c in chaves)), "outros")


def carregar() -> pd.DataFrame:
    partes = []
    colunas = {"din_instante", "id_subsistema", "id_estado", "nom_tipocombustivel"}
    colunas |= {"val_geracao", "nom_usina"}
    for arq in sorted((RAW_DIR / "geracao_horaria").glob("*.csv")):
        df = pd.read_csv(arq, sep=";", usecols=lambda c: c in colunas)
        df = df[
            df["id_subsistema"].astype(str).str.strip().isin(CODIGOS_SUBSISTEMA_SUL)
            & (df["id_estado"].astype(str).str.strip() == "RS")
            & ~df["nom_tipocombustivel"].astype(str).str.strip().isin(NAO_FOSSEIS)
        ]
        partes.append(df)
    df = pd.concat(partes, ignore_index=True)
    df["hora"] = pd.to_datetime(df["din_instante"]).dt.floor("h")
    df["usina"] = df["nom_usina"].astype(str).str.strip()
    df["polo"] = df["usina"].map(polo_de)
    return df


def eventos(serie: pd.Series, limiar: float) -> int:
    estado = (serie.rolling(JANELA_ESTADO_H, min_periods=JANELA_ESTADO_H).mean() > limiar).astype(
        float
    )
    return int(((estado.shift(1) == 0) & (estado == 1)).sum())


def main() -> None:
    df = carregar()

    print("=== Usinas fósseis do RS ===")
    usinas = (
        df.groupby(["polo", "usina", "nom_tipocombustivel"])["val_geracao"]
        .agg(media_mw="mean", horas="size")
        .round(1)
        .reset_index()
        .sort_values(["polo", "media_mw"], ascending=[True, False])
    )
    print(usinas.to_string(index=False))

    grade = pd.date_range(df["hora"].min(), df["hora"].max(), freq="h")
    por_polo = (
        df.pivot_table(index="hora", columns="polo", values="val_geracao", aggfunc="sum")
        .reindex(grade)
        .fillna(0)
    )
    por_polo["estado_todo"] = por_polo.sum(axis=1)
    corte = grade[int(len(grade) * FRACAO_TREINO) - 1]
    treino, teste = por_polo.loc[:corte], por_polo.loc[corte:]

    print(f"\n=== Períodos críticos por polo (treino até {corte:%d/%m/%Y}) ===")
    linhas = []
    for polo in por_polo.columns:
        limiar = float(treino[polo].quantile(PERCENTIL_ALVO))
        linhas.append(
            {
                "polo": polo,
                "media_mw": round(float(por_polo[polo].mean()), 1),
                "limiar_p75_mw": round(limiar, 1),
                "horas_desligado_pct": round(float((por_polo[polo] < 1).mean()) * 100, 1),
                "inicios_treino": eventos(treino[polo], limiar),
                "inicios_teste": eventos(teste[polo], limiar),
            }
        )
    print(pd.DataFrame(linhas).to_string(index=False))
    print(
        "\nLeitura: com menos de ~10 inícios no teste, as porcentagens de um polo ficam "
        "instáveis demais. 'estado_todo' é o alerta atual (aproximado)."
    )


if __name__ == "__main__":
    main()

"""Random Forest enxuto ou proximidade? Compara erro e avisos SÓ na validação (treino).

    uv run python comparar_avisos.py        (depois do train.py; só imprime)

Motivo: em 15/12 o Random Forest enxuto teve o menor Brier na validação, mas o limiar de aviso
por F1 deu 5,2 avisos falsos por mês no teste, contra 1,9 da proximidade. A ideia de rever o
limiar veio do teste; a escolha, porém, é feita aqui, sem ele.

Cada dobra usa calibração e limiar aprendidos só nas dobras anteriores, como no train.py.

Regra fixada antes de rodar: o Random Forest avisa a partir da faixa ALTA (60%, corte fixado em
03/12) se, na validação, isso der
    * avisos falsos por mês no máximo iguais aos da proximidade, e
    * pelo menos tantos inícios avisados quanto ela.
"""

import pandas as pd
from sklearn.metrics import brier_score_loss

from calibracao import Calibrador
from config import ARTIFACTS_DIR, COL_TEMPO, FAIXAS_CONFIANCA
from train import carregar_dados, escolher_limiar_aviso, eventos_de_inicio, metricas_avisos

REFERENCIA = "proximidade"
CANDIDATO = "random_forest_enxuto__completo"
CORTE_ALTA = dict(FAIXAS_CONFIANCA)["alta"]


def prever_dobras(oof: pd.DataFrame, metodo: str) -> pd.DataFrame:
    """Probabilidade calibrada e limiar F1 de cada dobra, aprendidos só no passado."""
    partes = []
    for k in sorted(oof["dobra"].unique()):
        passado, atual = oof[oof["dobra"] < k], oof[oof["dobra"] == k].copy()
        if passado["y"].nunique() < 2:
            continue
        calibrador = Calibrador(metodo).fit(passado["escore"], passado["y"])
        atual["prob"] = calibrador.predict(atual["escore"])
        atual["limiar_f1"] = escolher_limiar_aviso(
            passado["y"], calibrador.predict(passado["escore"])
        )
        partes.append(atual)
    return pd.concat(partes, ignore_index=True)


def resumir(nome: str, prev: pd.DataFrame, limiar, eventos: pd.DatetimeIndex) -> dict:
    inicio, fim = prev[COL_TEMPO].min(), prev[COL_TEMPO].max()
    no_periodo = eventos[(eventos >= inicio) & (eventos <= fim)]
    m = metricas_avisos(
        prev[COL_TEMPO], prev["y"].to_numpy(), (prev["prob"] >= limiar).to_numpy(), no_periodo
    )
    return {
        "opcao": nome,
        "avisos": m["avisos_emitidos"],
        "confirmados": m["avisos_confirmados"],
        "falsos_por_mes": round(m["avisos_falsos_por_mes"], 2),
        "inicios_avisados": m["eventos_avisados"],
        "inicios": m["eventos"],
    }


def executar() -> bool:
    df, _, _ = carregar_dados()
    eventos = eventos_de_inicio(df[df["conjunto"] == "treino"].reset_index(drop=True))
    oof = pd.read_csv(ARTIFACTS_DIR / "validacao_oof.csv", parse_dates=[COL_TEMPO])
    metodos = pd.read_csv(ARTIFACTS_DIR / "comparativo.csv").set_index("combinacao")["calibracao"]
    prev = {
        nome: prever_dobras(oof[oof["combinacao"] == nome], metodos[nome])
        for nome in (REFERENCIA, CANDIDATO)
    }

    print("Brier por dobra da validação (menor = melhor):")
    brier = pd.DataFrame(
        {
            nome: {
                int(k): brier_score_loss(g["y"], g["prob"], labels=[0, 1])
                for k, g in p.groupby("dobra")
            }
            for nome, p in prev.items()
        }
    )
    print(brier.round(3).to_string())
    melhores = int((brier[CANDIDATO] < brier[REFERENCIA]).sum())
    print(f"Random Forest melhor em {melhores} de {len(brier)} dobras\n")

    ref, rf = prev[REFERENCIA], prev[CANDIDATO]
    base = resumir("proximidade, limiar F1 (atual)", ref, ref["limiar_f1"], eventos)
    alta = resumir("random forest, faixa alta", rf, CORTE_ALTA, eventos)
    opcoes = [base, resumir("random forest, limiar F1", rf, rf["limiar_f1"], eventos), alta]
    print("Avisos na validação:")
    print(pd.DataFrame(opcoes).to_string(index=False))

    passou = (
        alta["falsos_por_mes"] <= base["falsos_por_mes"]
        and alta["inicios_avisados"] >= base["inicios_avisados"]
    )
    print(f"\nRandom Forest avisando só na faixa alta: {'PASSOU' if passou else 'NÃO PASSOU'}")
    return passou


if __name__ == "__main__":
    executar()

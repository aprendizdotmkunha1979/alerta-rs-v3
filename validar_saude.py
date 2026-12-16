"""Validação de saúde: há mais internações respiratórias depois dos dias de risco alto?

    uv run python ingest_sih.py      (antes; ver o próprio arquivo)
    uv run python validar_saude.py

Protocolo completo e justificativas: PROTOCOLO_SAUDE.md, fixado ANTES de ver as internações.
    * uma previsão por dia, a das 00h do dia D, pelas mesmas regras do app;
    * resultado: internações respiratórias (CID-10 J) de D+1 a D+3, somadas;
    * razão de taxas (RR) por regressão de Poisson, comparando dias do MESMO mês e ano e
      descontando dia da semana e temperatura;
    * intervalo de 90% por reamostragem de blocos de BLOCO_DIAS dias;
    * critério 1: RR alto x baixo com o intervalo inteiro acima de 1;
    * critério 2 (controle): o mesmo cálculo com lesões (CID-10 S) NÃO passa no critério 1.
Os demais recortes são descritivos: não decidem nada. Se falhar, registrar assim mesmo.
O DATASUS não entra no treino, no limiar nem em nenhum parâmetro do sistema.
"""

import json

import numpy as np
import pandas as pd

from app_logica import carregar_horas, carregar_modelo
from config import ARTIFACTS_DIR, BOOTSTRAP_NIVEL, BOOTSTRAP_SORTEIOS, COL_TEMPO, SEMENTE
from ingest_sih import SAIDA as ENTRADA
from validar_so2 import risco_diario

COL_TEMPERATURA = "rs_temp_media_c"
JANELA_D = (1, 3)  # D+1 a D+3
JANELA_TEMPERATURA_D = 10  # média de D-6 a D+3: o frio age com alguns dias de atraso
BLOCO_DIAS = 28  # surtos de vírus duram semanas; blocos de 7 dias dariam intervalos curtos
MIN_DIAS_POR_GRUPO = 30
MIN_MESES_COM_OS_DOIS = 6  # só meses com risco alto E baixo informam a comparação
RIDGE = 1e-3  # evita divergência em meses quase sem internações
PRINCIPAL, CONTROLE = "resp_todas", "controle_todas"
DESCRITIVOS = ("resp_sem_bage", "resp_menor5", "resp_60mais")


def soma_seguinte(serie: pd.Series, primeiro: int, ultimo: int) -> pd.Series:
    """Soma de D+primeiro a D+ultimo; vazia se faltar algum dia."""
    n = ultimo - primeiro + 1
    return serie.rolling(n, min_periods=n).sum().shift(-ultimo)


def temperatura_da_janela(horas: pd.DataFrame) -> pd.Series:
    diaria = horas.groupby(horas[COL_TEMPO].dt.normalize())[COL_TEMPERATURA].mean()
    diaria = diaria.reindex(pd.date_range(diaria.index.min(), diaria.index.max(), freq="D"))
    media = diaria.rolling(JANELA_TEMPERATURA_D, min_periods=JANELA_TEMPERATURA_D - 3).mean()
    return media.shift(-JANELA_D[1])


def matriz(dias: pd.DataFrame) -> np.ndarray:
    """Colunas: risco alto, risco moderado, temperatura, temperatura², dia da semana, mês/ano."""
    t = dias["temperatura"]
    t = (t - t.mean()) / t.std()
    semana = pd.get_dummies(dias["dia"].dt.day_of_week, drop_first=True)
    mes = pd.get_dummies(dias["dia"].dt.to_period("M").astype(str))
    risco = np.column_stack([dias["risco"] == "alta", dias["risco"] == "moderada"])
    return np.column_stack([risco, t, t**2, semana, mes]).astype(float)


def ajustar_poisson(x: np.ndarray, y: np.ndarray, inicio: np.ndarray | None = None) -> np.ndarray:
    """Coeficientes (log da razão de taxas) por Newton, com penalização mínima."""
    if inicio is None:
        alvo = np.log(y + 0.5)
        inicio = np.linalg.solve(x.T @ x + RIDGE * np.eye(x.shape[1]), x.T @ alvo)
    beta = inicio
    for _ in range(50):
        mu = np.exp(np.clip(x @ beta, -20, 20))
        gradiente = x.T @ (y - mu) - RIDGE * beta
        passo = np.linalg.solve((x * mu[:, None]).T @ x + RIDGE * np.eye(x.shape[1]), gradiente)
        beta = beta + np.clip(passo, -2, 2)
        if np.abs(passo).max() < 1e-6:
            break
    return beta


def razoes(dias: pd.DataFrame, coluna: str, sorteios: int = BOOTSTRAP_SORTEIOS) -> dict:
    """RR alto x baixo e moderado x baixo, com intervalo por blocos de dias."""
    dias = dias.dropna(subset=[coluna, "temperatura"]).reset_index(drop=True)
    grupos = dias["risco"].value_counts().to_dict()
    por_mes = dias.groupby(dias["dia"].dt.to_period("M"))["risco"].agg(set)
    meses = int(por_mes.map(lambda s: {"alta", "baixa"} <= s).sum())
    saida = {
        "desfecho": coluna,
        "dias": {g: int(grupos.get(g, 0)) for g in ("alta", "moderada", "baixa")},
        "media_D1_D3": dias.groupby("risco")[coluna].mean().round(2).to_dict(),
        "meses_com_alto_e_baixo": meses,
    }
    if min(grupos.get("alta", 0), grupos.get("baixa", 0)) < MIN_DIAS_POR_GRUPO:
        return {**saida, "motivo": f"menos de {MIN_DIAS_POR_GRUPO} dias num grupo"}
    if meses < MIN_MESES_COM_OS_DOIS:
        return {**saida, "motivo": f"menos de {MIN_MESES_COM_OS_DOIS} meses com os dois riscos"}

    x, y = matriz(dias), dias[coluna].to_numpy(dtype=float)
    beta = ajustar_poisson(x, y)
    bloco = ((dias["dia"] - dias["dia"].min()).dt.days // BLOCO_DIAS).to_numpy()
    indices = [np.flatnonzero(bloco == b) for b in np.unique(bloco)]
    rng = np.random.default_rng(SEMENTE)
    amostras = []
    for _ in range(sorteios):
        idx = np.concatenate([indices[i] for i in rng.integers(0, len(indices), len(indices))])
        amostras.append(ajustar_poisson(x[idx], y[idx], beta)[:2])
    amostras = np.array(amostras)
    cauda = (1 - BOOTSTRAP_NIVEL) / 2
    limites = np.exp(np.quantile(amostras, [cauda, 1 - cauda], axis=0))
    for k, nome in enumerate(("alto_x_baixo", "moderado_x_baixo")):
        saida[nome] = {
            "rr": round(float(np.exp(beta[k])), 3),
            "intervalo": [round(float(v), 3) for v in limites[:, k]],
        }
    # Menor RR que este volume de dados detectaria em 80% das vezes (1,645 + 0,842 erros-padrão)
    saida["rr_detectavel"] = round(float(np.exp(2.487 * amostras[:, 0].std())), 2)
    return saida


def veredito(principal: dict, controle: dict) -> tuple[str, str]:
    if "motivo" in principal or "motivo" in controle:
        return "SEM DADOS", principal.get("motivo") or controle["motivo"]
    baixo, alto = principal["alto_x_baixo"]["intervalo"]
    if controle["alto_x_baixo"]["intervalo"][0] > 1:
        return "SUSPEITO", "as lesões também sobem no risco alto: o método pode estar enviesado"
    if baixo > 1:
        return "PASSOU", "associação com mais internações respiratórias; não prova causa"
    if alto < 1:
        return "NÃO PASSOU", "menos internações no risco alto: resultado contrário ao esperado"
    return "INCONCLUSIVO", (
        "o intervalo inclui 1; isso não prova ausência de efeito "
        f"(só detectaríamos bem RR a partir de {principal['rr_detectavel']})"
    )


def executar() -> dict:
    if not ENTRADA.exists():
        raise SystemExit(f"Falta {ENTRADA}: rode o ingest_sih.py antes.")
    internacoes = pd.read_csv(ENTRADA, sep=";", parse_dates=["dia"]).set_index("dia")
    horas = pd.concat(carregar_horas(), ignore_index=True).drop_duplicates(COL_TEMPO)
    dias = risco_diario(carregar_modelo(), horas).reset_index(drop=True)
    dias["temperatura"] = dias["dia"].map(temperatura_da_janela(horas))
    for coluna in (PRINCIPAL, CONTROLE, *DESCRITIVOS):
        dias[coluna] = dias["dia"].map(soma_seguinte(internacoes[coluna], *JANELA_D))
    dias = dias.dropna(subset=[PRINCIPAL, "temperatura"]).reset_index(drop=True)
    if dias.empty:
        raise SystemExit("Nenhum dia tem risco previsto, temperatura e internações juntos.")
    print(f"{len(dias)} dias, de {dias['dia'].min():%d/%m/%Y} a {dias['dia'].max():%d/%m/%Y}")

    resultados = {c: razoes(dias, c) for c in (PRINCIPAL, CONTROLE, *DESCRITIVOS)}
    for nome, r in resultados.items():
        papel = {PRINCIPAL: "PRINCIPAL", CONTROLE: "CONTROLE"}.get(nome, "descritivo")
        print(f"\n[{papel}] {nome}")
        for chave, valor in r.items():
            if chave != "desfecho":
                print(f"  {chave}: {valor}")
    situacao, motivo = veredito(resultados[PRINCIPAL], resultados[CONTROLE])
    print(f"\nResultado: {situacao} ({motivo})")

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    resultado = {"dias": len(dias), "situacao": situacao, "motivo": motivo, "analises": resultados}
    (ARTIFACTS_DIR / "validacao_saude.json").write_text(
        json.dumps(resultado, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return resultado


if __name__ == "__main__":
    executar()

"""Treino do alerta de INÍCIO de período crítico em até 48h, com índice de confiança (V3).

Pergunta para a UBS: "está calmo agora; o período crítico vai começar nas próximas 48h?"
Resposta: probabilidade CALIBRADA + faixa (baixa / média / alta) + taxa de acerto
histórica da faixa.

Modelos:
    logistica_enxuta          -> comparação (5 variáveis fixadas no config.py);
    random_forest             -> comparação (todos os atributos);
    random_forest_enxuto      -> PRODUTO desde 15/12 (Passo 16a): 8 variáveis fixadas no
                                 config.py, árvores rasas e folhas de pelo menos 100 horas;
    regressao_logistica       -> comparação (todos os atributos);
    proximidade               -> regra sem ML: quanto mais perto do limiar está a média
                                 de 24h, maior o risco. Também é calibrada, para a
                                 comparação ser justa.

Protocolo (nenhuma escolha olha o teste):
    1. Validação walk-forward dentro do treino: cada dobra treina só com o passado e
       prevê o bloco seguinte -> previsões "fora da amostra" (OOF), como em produção.
    2. Calibração transferida: na dobra k, o calibrador é ajustado nas dobras 1..k-1 e
       aplicado na k. A seleção da janela usa o Brier médio dessas dobras.
    3. Produto final (PRODUTO_FIXO): treinado em todo o treino + calibrador ajustado em
       todas as previsões OOF + limiar de aviso (LIMIAR_AVISO_PRODUTO).
    4. Teste: Brier, curva de confiabilidade, taxa de acerto por faixa, avisos/mês.

    uv run python train.py
"""

import json
import logging
from statistics import NormalDist

import joblib
import matplotlib
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from calibracao import Calibrador, RegraProximidade, escore_modelo, faixa_de
from config import (
    AGRUPAR_AVISOS_H,
    ARTIFACTS_DIR,
    ATRIBUTOS_ENXUTOS,
    ATRIBUTOS_RF_ENXUTO,
    BOOTSTRAP_BLOCO_DIAS,
    BOOTSTRAP_NIVEL,
    BOOTSTRAP_SORTEIOS,
    CLEANING_HISTORY_PATH,
    COL_ALVO,
    COL_ESTADO,
    COL_ESTADO_REAL,
    COL_TEMPO,
    COLUNAS_FORA_DO_MODELO,
    DATASET_PATH,
    EXPERIMENTO_MLFLOW,
    FAIXAS_CONFIANCA,
    FRACAO_INICIAL_CV,
    HORIZONTE_H,
    JANELA_ESTADO_H,
    LATENCIA_H,
    LIMIAR_AVISO_PRODUTO,
    MEIA_VIDA_PESO_DIAS,
    METADADOS_PATH,
    METODOS_CALIBRACAO,
    MODELO_PATH,
    MODELS_DIR,
    N_DOBRAS_VALIDACAO,
    PREFIXO_ENA_ENXUTO,
    PRODUTO_FIXO,
    PURGA_H,
    RF_ENXUTO_PARAMETROS,
    SEMENTE,
)

matplotlib.use("Agg")
import matplotlib.pyplot as plt

logging.getLogger("mlflow").setLevel(logging.WARNING)

COL_MEDIA_ESTADO = f"candiota_termica_mw_media_{JANELA_ESTADO_H}h"
JANELAS_TREINO = ("completo", "ponderado")
MIN_LINHAS_TREINO = 500


# --------------------------------------------------------------------- modelos
def criar_modelos() -> dict:
    return {
        # Aceita NaN (previsão do tempo ausente antes de 2024) desde o scikit-learn 1.4
        "random_forest": RandomForestClassifier(
            n_estimators=300,
            max_depth=12,
            min_samples_leaf=5,
            class_weight="balanced",
            random_state=SEMENTE,
            n_jobs=-1,
        ),
        # Sem class_weight: a calibração cuida da probabilidade
        "random_forest_enxuto": RandomForestClassifier(
            **RF_ENXUTO_PARAMETROS, random_state=SEMENTE, n_jobs=-1
        ),
        # Comparação: poucas variáveis fixadas no config.py; sem class_weight (a calibração
        # transforma o escore em probabilidade depois)
        "logistica_enxuta": Pipeline(
            [
                ("imputar", SimpleImputer(strategy="median")),
                ("padronizar", StandardScaler()),
                ("modelo", LogisticRegression(C=1.0, max_iter=5000, random_state=SEMENTE)),
            ]
        ),
        "regressao_logistica": Pipeline(
            [
                ("imputar", SimpleImputer(strategy="median", keep_empty_features=True)),
                ("padronizar", StandardScaler()),
                (
                    "modelo",
                    LogisticRegression(
                        C=1.0, class_weight="balanced", max_iter=5000, random_state=SEMENTE
                    ),
                ),
            ]
        ),
    }


def _argumentos_peso(modelo, pesos: np.ndarray | None) -> dict:
    if pesos is None:
        return {}
    if isinstance(modelo, Pipeline):
        return {f"{modelo.steps[-1][0]}__sample_weight": pesos}
    return {"sample_weight": pesos}


def pesos_amostra(df: pd.DataFrame, janela: str) -> np.ndarray | None:
    if janela != "ponderado":
        return None
    idade_dias = (df[COL_TEMPO].max() - df[COL_TEMPO]).dt.total_seconds() / 86400
    return np.power(0.5, idade_dias.to_numpy() / MEIA_VIDA_PESO_DIAS)


def ajustar(modelo_base, df: pd.DataFrame, features: list[str], janela: str):
    if len(df) < MIN_LINHAS_TREINO or df[COL_ALVO].nunique() < 2:
        return None
    modelo = clone(modelo_base)
    modelo.fit(df[features], df[COL_ALVO], **_argumentos_peso(modelo, pesos_amostra(df, janela)))
    return modelo


def atributos_enxutos(features: list[str], lista: tuple[str, ...] = ATRIBUTOS_ENXUTOS) -> list[str]:
    """Variáveis da lista (config.py) + uma coluna de ENA, só entre as disponíveis."""
    escolhidos = [c for c in lista if c in features]
    faltando = sorted(set(lista) - set(escolhidos))
    if faltando:
        print(f"  [Aviso] atributos enxutos ausentes no dataset: {faltando}")
    ena = [c for c in features if c.startswith(PREFIXO_ENA_ENXUTO)]
    ena_bruta = [c for c in ena if "bruta" in c]
    if ena_bruta or ena:
        escolhidos.append((ena_bruta or ena)[0])
    return escolhidos


def escore_proximidade(df: pd.DataFrame) -> np.ndarray:
    """Regra de referência: média de 24h atual (quanto maior, mais perto do limiar)."""
    return df[COL_MEDIA_ESTADO].to_numpy(dtype=float)


# ------------------------------------------------------------------ calibração
# Calibrador e faixa_de ficam em calibracao.py (o app precisa abrir o joblib).
def escolher_limiar_aviso(y: np.ndarray, prob: np.ndarray) -> float:
    """Limiar de probabilidade que maximiza F1 (com ~50% de positivos, F2 alertava sempre)."""
    precisao, recall, limiares = precision_recall_curve(y, prob)
    f1 = 2 * precisao[:-1] * recall[:-1] / np.clip(precisao[:-1] + recall[:-1], 1e-12, None)
    return float(limiares[int(np.argmax(f1))]) if len(limiares) else 0.5


# ------------------------------------------------------------------------ dados
def carregar_dados() -> tuple[pd.DataFrame, list[str], dict]:
    historico = json.loads(CLEANING_HISTORY_PATH.read_text(encoding="utf-8"))
    if historico.get("versao") != "V3":
        msg = "Dataset de versão antiga: rode `uv run python features.py` (V3)."
        raise ValueError(msg)
    df = pd.read_csv(DATASET_PATH, parse_dates=[COL_TEMPO]).sort_values(COL_TEMPO)
    if COL_ESTADO_REAL not in df:
        msg = f"Dataset sem `{COL_ESTADO_REAL}`: rode `uv run python features.py` de novo."
        raise ValueError(msg)
    features = [
        c for c in historico["features_modelo"] if c in df and c not in COLUNAS_FORA_DO_MODELO
    ]
    assert COL_ESTADO_REAL not in features, "estado real não pode ser atributo"
    return df.reset_index(drop=True), features, historico


def calmas(df: pd.DataFrame) -> pd.DataFrame:
    return df[df[COL_ESTADO] == 0]


def dobras_walk_forward(df: pd.DataFrame):
    """Janela expansiva: blocos de validação na metade final do treino, com purga."""
    t_ini, t_fim = df[COL_TEMPO].min(), df[COL_TEMPO].max()
    t_cv = t_ini + (t_fim - t_ini) * FRACAO_INICIAL_CV
    bordas = [t_cv + (t_fim - t_cv) * k / N_DOBRAS_VALIDACAO for k in range(N_DOBRAS_VALIDACAO + 1)]
    for k in range(N_DOBRAS_VALIDACAO):
        treino = df[df[COL_TEMPO] <= bordas[k] - pd.Timedelta(hours=PURGA_H)]
        validacao = df[(df[COL_TEMPO] > bordas[k]) & (df[COL_TEMPO] <= bordas[k + 1])]
        yield k + 1, treino, validacao


# ------------------------------------------------------------------- validação
def previsoes_oof(
    modelo_base, treino: pd.DataFrame, features: list[str], janela: str | None
) -> pd.DataFrame:
    """Escore fora da amostra de cada dobra (modelo treinado só com o passado).

    modelo_base=None avalia a regra de proximidade (sem treino).
    """
    partes = []
    for k, tr, val in dobras_walk_forward(treino):
        tr, val = calmas(tr), calmas(val)
        if val.empty:
            continue
        if modelo_base is None:
            escore = escore_proximidade(val)
        else:
            modelo = ajustar(modelo_base, tr, features, janela)
            if modelo is None:
                continue
            escore = modelo.predict_proba(val[features])[:, 1]
        partes.append(
            pd.DataFrame(
                {
                    COL_TEMPO: val[COL_TEMPO].to_numpy(),
                    "dobra": k,
                    "y": val[COL_ALVO],
                    "escore": escore,
                }
            )
        )
    return pd.concat(partes, ignore_index=True)


def avaliar_oof(oof: pd.DataFrame, metodo: str) -> dict:
    """Calibração e limiar transferidos: dobra k usa só o que foi aprendido em 1..k-1."""
    linhas = []
    for k in sorted(oof["dobra"].unique()):
        passado, atual = oof[oof["dobra"] < k], oof[oof["dobra"] == k]
        if passado["y"].nunique() < 2 or atual["y"].nunique() < 2:
            continue
        cal = Calibrador(metodo).fit(passado["escore"], passado["y"])
        limiar = escolher_limiar_aviso(passado["y"], cal.predict(passado["escore"]))
        prob = cal.predict(atual["escore"])
        linhas.append(
            {
                "dobra": int(k),
                "brier": brier_score_loss(atual["y"], prob),
                "brier_referencia": brier_score_loss(
                    atual["y"], np.full(len(atual), passado["y"].mean())
                ),
                "pr_auc": average_precision_score(atual["y"], atual["escore"]),
                "f1": f1_score(atual["y"], prob >= limiar, zero_division=0),
            }
        )
    if not linhas:
        msg = "Nenhuma dobra avaliável: há poucos inícios no treino (reduza N_DOBRAS_VALIDACAO)."
        raise RuntimeError(msg)
    return {"dobras": linhas, **pd.DataFrame(linhas).drop(columns="dobra").mean().to_dict()}


def escolher_calibracao(oof: pd.DataFrame) -> tuple[str, dict, dict[str, float]]:
    """Testa os métodos de calibração na validação e fica com o de menor Brier médio."""
    cvs = {m: avaliar_oof(oof, m) for m in METODOS_CALIBRACAO}
    metodo = min(cvs, key=lambda m: cvs[m]["brier"])
    return metodo, cvs[metodo], {m: cv["brier"] for m, cv in cvs.items()}


# --------------------------------------------------------------------- métricas
def eventos_de_inicio(df: pd.DataFrame, coluna: str = COL_ESTADO_REAL) -> pd.DatetimeIndex:
    """Horas em que o estado REAL passa de calmo para crítico (hora a hora contígua).

    Usa o estado real, e não o conhecido: com 48h de atraso do ONS, o estado conhecido só
    vira crítico 48h depois do início de verdade. Contar pelo conhecido empurrava os
    eventos 48h para a frente e inflava avisos confirmados e antecedência (até V3 de
    04/12 a antecedência mediana saía sempre 48h). Horas com estado real vazio não
    geram evento.
    """
    serie = df.set_index(COL_TEMPO)[coluna]
    contigua = serie.index.to_series().diff() == pd.Timedelta(hours=1)
    mudou = (serie.shift(1) == 0) & (serie == 1) & contigua
    return serie.index[mudou.to_numpy()]


def metricas_avisos(
    tempos: pd.Series, y: np.ndarray, pred: np.ndarray, eventos: pd.DatetimeIndex
) -> dict:
    """Métricas no nível que a UBS vive: avisos, avisos falsos por mês, antecedência."""
    pred = np.asarray(pred, dtype=bool)
    alertas = tempos[pred]
    meses = max((tempos.max() - tempos.min()).total_seconds() / 86400 / 30.44, 1e-9)

    avisados, antecedencias = 0, []
    for t in eventos:
        antes = alertas[(alertas >= t - pd.Timedelta(hours=HORIZONTE_H)) & (alertas < t)]
        if len(antes):
            avisados += 1
            antecedencias.append((t - antes.min()).total_seconds() / 3600)

    episodios = (alertas.diff() > pd.Timedelta(hours=AGRUPAR_AVISOS_H)).cumsum()
    confirmados = 0
    for _, horas in alertas.groupby(episodios):
        ini, fim = horas.min(), horas.max() + pd.Timedelta(hours=HORIZONTE_H)
        confirmados += bool(((eventos > ini) & (eventos <= fim)).any())
    n_avisos = int(episodios.nunique()) if len(alertas) else 0

    return {
        "avisos_emitidos": n_avisos,
        "avisos_confirmados": confirmados,
        "avisos_confirmados_pct": confirmados / n_avisos if n_avisos else float("nan"),
        "avisos_confirmados_ic": intervalo_wilson(confirmados, n_avisos),
        "avisos_falsos_por_mes": (n_avisos - confirmados) / meses,
        "eventos": len(eventos),
        "eventos_avisados": avisados,
        "antecedencia_mediana_h": float(np.median(antecedencias)) if antecedencias else np.nan,
        "taxa_horas_com_alerta": float(pred.mean()),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
    }


def tabela_faixas(tempos: pd.Series, y: np.ndarray, prob: np.ndarray, eventos) -> pd.DataFrame:
    """Para cada faixa: quantas horas e em quantas o período crítico começou mesmo.

    `acerto_pct` é o número mostrado à UBS ("quando dissemos ALTA, começou em X%").
    `eventos_com_faixa_antes` conta os inícios reais precedidos (48h antes) pela faixa.
    """
    faixas = faixa_de(prob)
    linhas = []
    for nome, _ in FAIXAS_CONFIANCA:
        m = faixas == nome
        horas_faixa = tempos[m]
        com_faixa = sum(
            bool(((horas_faixa >= t - pd.Timedelta(hours=HORIZONTE_H)) & (horas_faixa < t)).any())
            for t in eventos
        )
        linhas.append(
            {
                "faixa": nome,
                "horas": int(m.sum()),
                "horas_pct": float(m.mean()),
                "inicio_confirmado": int(y[m].sum()),
                "acerto_pct": float(y[m].mean()) if m.any() else float("nan"),
                "prob_media": float(prob[m].mean()) if m.any() else float("nan"),
                "eventos_com_faixa_antes": com_faixa,
            }
        )
    return pd.DataFrame(linhas)


def curva_confiabilidade(y: np.ndarray, prob: np.ndarray, n: int = 10) -> pd.DataFrame:
    cortes = np.linspace(0, 1, n + 1)
    grupo = np.clip(np.digitize(prob, cortes[1:-1]), 0, n - 1)
    df = pd.DataFrame({"grupo": grupo, "prob": prob, "y": y})
    return (
        df.groupby("grupo")
        .agg(prob_prevista=("prob", "mean"), freq_observada=("y", "mean"), horas=("y", "size"))
        .reset_index(drop=True)
    )


def intervalo_wilson(acertos: int, total: int, nivel: float = BOOTSTRAP_NIVEL) -> list[float]:
    """Intervalo de Wilson para uma proporção (ex.: avisos confirmados / emitidos)."""
    if total == 0:
        return [float("nan"), float("nan")]
    z = NormalDist().inv_cdf(0.5 + nivel / 2)
    p = acertos / total
    centro = (p + z**2 / (2 * total)) / (1 + z**2 / total)
    meia = z * np.sqrt(p * (1 - p) / total + z**2 / (4 * total**2)) / (1 + z**2 / total)
    return [float(centro - meia), float(centro + meia)]


def intervalos_bootstrap(
    teste_calmo: pd.DataFrame, prob_produto: np.ndarray, prob_regra: np.ndarray
) -> dict:
    """Intervalos de 90% no teste, reamostrando blocos de 7 dias com reposição.

    `prob_regra` é a probabilidade do candidato de comparação (a regra, ou o melhor dos
    outros quando o produto é a própria regra); a chave `brier_regra` foi mantida.

    Horas vizinhas não são independentes: sortear horas soltas daria intervalos estreitos
    demais. Sorteando semanas inteiras, a incerteza reflete os poucos episódios do teste.
    """
    y = teste_calmo[COL_ALVO].to_numpy(dtype=int)
    tempos = teste_calmo[COL_TEMPO]
    bloco = ((tempos - tempos.min()).dt.days // BOOTSTRAP_BLOCO_DIAS).to_numpy()
    indices = [np.flatnonzero(bloco == b) for b in np.unique(bloco)]
    faixas = faixa_de(prob_produto)
    rng = np.random.default_rng(SEMENTE)

    linhas = []
    for _ in range(BOOTSTRAP_SORTEIOS):
        escolhidos = rng.integers(0, len(indices), len(indices))
        idx = np.concatenate([indices[i] for i in escolhidos])
        ys = y[idx]
        linha = {
            "brier_produto": np.mean((prob_produto[idx] - ys) ** 2),
            "brier_regra": np.mean((prob_regra[idx] - ys) ** 2),
        }
        for nome, _ in FAIXAS_CONFIANCA:
            m = faixas[idx] == nome
            linha[f"acerto_{nome}"] = ys[m].mean() if m.any() else np.nan
        linhas.append(linha)
    sorteios = pd.DataFrame(linhas)
    sorteios["diferenca_brier"] = sorteios["brier_produto"] - sorteios["brier_regra"]

    q = [(1 - BOOTSTRAP_NIVEL) / 2, 1 - (1 - BOOTSTRAP_NIVEL) / 2]
    return {
        "nivel": BOOTSTRAP_NIVEL,
        "bloco_dias": BOOTSTRAP_BLOCO_DIAS,
        "blocos": len(indices),
        **{c: [float(v) for v in sorteios[c].quantile(q)] for c in sorteios.columns},
        # fração dos sorteios em que o modelo teve Brier menor que a regra
        "prob_produto_melhor_que_regra": float((sorteios["diferenca_brier"] < 0).mean()),
    }


def avaliar_teste(teste_calmo: pd.DataFrame, prob: np.ndarray, limiar: float, eventos) -> dict:
    y = teste_calmo[COL_ALVO].to_numpy(dtype=int)
    base = float(y.mean())
    brier = brier_score_loss(y, prob)
    # Com 48h de atraso, parte das horas "calmas" já está crítica de verdade (o período
    # começou e o ONS ainda não publicou). Nessas horas o alvo é 1 quase de graça.
    ja_critico = teste_calmo[COL_ESTADO_REAL].to_numpy() == 1
    return {
        "brier": brier,
        "brier_skill": 1 - brier / brier_score_loss(y, np.full(len(y), base)),
        "pr_auc": average_precision_score(y, prob),
        "pct_inicio": base,
        "positivos_ja_criticos_pct": float(ja_critico[y == 1].mean()) if y.any() else np.nan,
        **metricas_avisos(teste_calmo[COL_TEMPO], y, prob >= limiar, eventos),
    }


# ------------------------------------------------------------------- artefatos
def grafico_confiabilidade(curvas: dict[str, pd.DataFrame]) -> str:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    caminho = ARTIFACTS_DIR / "confiabilidade_teste.png"
    fig, ax = plt.subplots(figsize=(5.5, 5))
    ax.plot([0, 1], [0, 1], color="gray", linestyle="--", linewidth=1, label="calibração perfeita")
    for nome, curva in curvas.items():
        ax.plot(curva["prob_prevista"], curva["freq_observada"], marker="o", label=nome)
    ax.set_xlabel("Probabilidade prevista (calibrada)")
    ax.set_ylabel("Frequência observada de início em 48h")
    ax.set_title("Confiabilidade no teste")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    fig.savefig(caminho, dpi=150)
    plt.close(fig)
    return str(caminho)


def registrar_modelo_mlflow(modelo) -> None:
    try:
        import skops.io as sio

        confiaveis = sio.get_untrusted_types(data=sio.dumps(modelo))
    except ImportError:
        mlflow.sklearn.log_model(modelo, name="model")
        return
    mlflow.sklearn.log_model(modelo, name="model", skops_trusted_types=confiaveis)


def logar_metricas(metricas: dict, prefixo: str = "") -> None:
    mlflow.log_metrics(
        {
            f"{prefixo}{k}": float(v)
            for k, v in metricas.items()
            if isinstance(v, int | float | np.floating) and pd.notna(v)
        }
    )


# --------------------------------------------------------------------- pipeline
def executar() -> None:
    df, features, historico = carregar_dados()
    treino = df[df["conjunto"] == "treino"].reset_index(drop=True)
    teste = df[df["conjunto"] == "teste"].reset_index(drop=True)
    teste_calmo = calmas(teste).reset_index(drop=True)
    eventos = eventos_de_inicio(teste)
    limiar_mw = historico["limiar_acionamento_critico_mw"]
    print(
        f"Alerta de início em até {HORIZONTE_H}h | ONS com {LATENCIA_H}h de atraso | "
        f"limiar {limiar_mw} MWmed | {len(features)} atributos"
    )
    print(
        f"Treino: {len(calmas(treino))}h calmas | Teste: {len(teste_calmo)}h calmas, "
        f"{len(eventos)} inícios ({teste[COL_TEMPO].min():%d/%m/%Y} a "
        f"{teste[COL_TEMPO].max():%d/%m/%Y})"
    )

    mlflow.set_experiment(EXPERIMENTO_MLFLOW)
    modelos = criar_modelos()
    enxutos = {
        "logistica_enxuta": atributos_enxutos(features),
        "random_forest_enxuto": atributos_enxutos(features, ATRIBUTOS_RF_ENXUTO),
    }
    for nome, atributos in enxutos.items():
        print(f"{nome}: {', '.join(atributos)}")
    candidatos = [("proximidade", None, None, [COL_MEDIA_ESTADO])] + [
        (f"{nome}__{janela}", modelo, janela, enxutos.get(nome, features))
        for nome, modelo in modelos.items()
        for janela in JANELAS_TREINO
    ]

    resultados, oofs, curvas = [], [], {}
    for nome, modelo_base, janela, atributos in candidatos:
        oof = previsoes_oof(modelo_base, treino, atributos, janela)
        metodo, cv, cv_por_metodo = escolher_calibracao(oof)
        calibrador = Calibrador(metodo).fit(oof["escore"], oof["y"])
        limiar = escolher_limiar_aviso(oof["y"], calibrador.predict(oof["escore"]))
        if nome == PRODUTO_FIXO and LIMIAR_AVISO_PRODUTO is not None:
            limiar = LIMIAR_AVISO_PRODUTO

        if modelo_base is None:
            modelo = RegraProximidade(COL_MEDIA_ESTADO)
            escore = escore_modelo(modelo, teste_calmo)
        else:
            modelo = ajustar(modelo_base, calmas(treino), atributos, janela)
            escore = modelo.predict_proba(teste_calmo[atributos])[:, 1]
        prob = calibrador.predict(escore)
        m = avaliar_teste(teste_calmo, prob, limiar, eventos)
        faixas = tabela_faixas(
            teste_calmo[COL_TEMPO], teste_calmo[COL_ALVO].to_numpy(dtype=int), prob, eventos
        )
        curvas[nome] = curva_confiabilidade(teste_calmo[COL_ALVO].to_numpy(dtype=int), prob)

        with mlflow.start_run(run_name=nome):
            mlflow.log_params(
                {
                    "modelo": nome.split("__")[0],
                    "janela_treino": janela or "-",
                    "calibracao": metodo,
                    "limiar_aviso": round(limiar, 4),
                    "horizonte_h": HORIZONTE_H,
                    "latencia_ons_h": LATENCIA_H,
                    "limiar_mw": limiar_mw,
                    "n_atributos": len(atributos),
                }
            )
            logar_metricas(m, "teste_")
            logar_metricas({k: v for k, v in cv.items() if k != "dobras"}, "cv_")
            logar_metricas({f"brier_{m}": b for m, b in cv_por_metodo.items()}, "cv_")
            caminho_faixas = ARTIFACTS_DIR / f"faixas_{nome}.csv"
            ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
            faixas.to_csv(caminho_faixas, index=False)
            mlflow.log_artifact(str(caminho_faixas))
            if hasattr(modelo, "feature_importances_"):
                caminho_imp = ARTIFACTS_DIR / f"importancias_{nome}.csv"
                pd.Series(
                    modelo.feature_importances_, index=atributos, name="importancia"
                ).sort_values(ascending=False).to_csv(caminho_imp, index_label="atributo")
                mlflow.log_artifact(str(caminho_imp))
            if isinstance(modelo, Pipeline):
                caminho_coef = ARTIFACTS_DIR / f"coeficientes_{nome}.csv"
                pd.Series(
                    modelo.steps[-1][1].coef_[0], index=atributos, name="coeficiente_padronizado"
                ).sort_values(key=abs, ascending=False).to_csv(caminho_coef, index_label="atributo")
                mlflow.log_artifact(str(caminho_coef))
            if modelo is not None:
                registrar_modelo_mlflow(modelo)

        resultados.append(
            {
                "nome": nome,
                "modelo": modelo,
                "atributos": atributos,
                "calibrador": calibrador,
                "calibracao": metodo,
                "cv_brier_por_metodo": cv_por_metodo,
                "limiar": limiar,
                "cv": cv,
                "teste": m,
                "faixas": faixas,
                "prob": prob,
            }
        )
        oofs.append(oof.assign(combinacao=nome))
        print(
            f"  {nome:<32} {metodo[:4]} CV Brier {cv['brier']:.3f} "
            f"(ref {cv['brier_referencia']:.3f}) "
            f"PR-AUC {cv['pr_auc']:.2f} || teste: Brier {m['brier']:.3f} "
            f"skill {m['brier_skill']:+.2f} | avisos {m['avisos_confirmados']}/"
            f"{m['avisos_emitidos']}, {m['avisos_falsos_por_mes']:.1f} falsos/mês"
        )

    # Produto: o PRODUTO_FIXO do config.py ou, se for None, o candidato de menor Brier na
    # validação, entre TODOS (regra incluída). A comparação mostrada é a regra; se o produto
    # for a própria regra, a comparação é o melhor dos outros candidatos na validação.
    def criterio(r):
        return (r["cv"]["brier"], -r["cv"]["pr_auc"])

    menor_brier = min(resultados, key=criterio)
    por_nome = {r["nome"]: r for r in resultados}
    melhor = por_nome[PRODUTO_FIXO] if PRODUTO_FIXO else menor_brier
    regra = resultados[0]
    comparacao = (
        regra
        if melhor is not regra
        else min([r for r in resultados if r is not regra], key=criterio)
    )
    origem = "fixo no config.py" if PRODUTO_FIXO else "menor Brier na validação"
    print(
        f"\n-> Menor Brier na validação: {menor_brier['nome']} ({menor_brier['cv']['brier']:.3f})"
        f"\n-> Produto ({origem}): {melhor['nome']}, calibração "
        f"{melhor['calibracao']} (CV Brier: "
        + ", ".join(f"{k} {v:.3f}" for k, v in melhor["cv_brier_por_metodo"].items())
        + ")"
    )
    intervalos = intervalos_bootstrap(teste_calmo, melhor["prob"], comparacao["prob"])

    # Artefatos
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        [
            {
                "combinacao": r["nome"],
                "selecionado": r is melhor,
                "calibracao": r["calibracao"],
                **{f"cv_{k}": v for k, v in r["cv"].items() if k != "dobras"},
                **{f"cv_brier_{k}": v for k, v in r["cv_brier_por_metodo"].items()},
                "limiar_aviso": r["limiar"],
                **{f"teste_{k}": v for k, v in r["teste"].items()},
            }
            for r in resultados
        ]
    ).to_csv(ARTIFACTS_DIR / "comparativo.csv", index=False)
    pd.concat(oofs, ignore_index=True).to_csv(ARTIFACTS_DIR / "validacao_oof.csv", index=False)
    melhor["faixas"].to_csv(ARTIFACTS_DIR / "faixas_produto.csv", index=False)
    grafico = grafico_confiabilidade(
        {
            f"{melhor['nome']} (produto)": curvas[melhor["nome"]],
            comparacao["nome"]: curvas[comparacao["nome"]],
        }
    )
    with mlflow.start_run(run_name="resumo_produto"):
        mlflow.log_param("selecionado", melhor["nome"])
        mlflow.log_artifact(grafico)
        mlflow.log_artifact(str(ARTIFACTS_DIR / "comparativo.csv"))

    faixas_app = [
        {
            "faixa": f["faixa"],
            "prob_minima": corte,
            "acerto_teste_pct": f["acerto_pct"],
            "horas_teste": f["horas"],
        }
        for (_, corte), f in zip(FAIXAS_CONFIANCA, melhor["faixas"].to_dict("records"), strict=True)
    ]
    joblib.dump(
        {
            "modelo": melhor["modelo"],
            "calibrador": melhor["calibrador"],
            "calibracao": melhor["calibracao"],
            "nome": melhor["nome"],
            "features": melhor["atributos"],
            "limiar_aviso": melhor["limiar"],
            "faixas": faixas_app,
            "limiar_mw": limiar_mw,
            "horizonte_h": HORIZONTE_H,
            "latencia_dados_ons_h": LATENCIA_H,
            "treinado_ate": str(treino[COL_TEMPO].max()),
        },
        MODELO_PATH,
    )
    metadados = {
        "selecionado": melhor["nome"],
        "criterio_selecao": f"produto: {origem}",
        "menor_cv_brier_nome": menor_brier["nome"],
        "menor_cv_brier": menor_brier["cv"]["brier"],
        "calibracao": melhor["calibracao"],
        "cv_brier_por_calibracao": melhor["cv_brier_por_metodo"],
        "limiar_aviso": melhor["limiar"],
        "cv": melhor["cv"],
        "teste": melhor["teste"],
        "intervalos_teste": intervalos,
        "faixas_teste": faixas_app,
        "comparacao_nome": comparacao["nome"],
        "comparacao_teste": comparacao["teste"],
        "comparacao_faixas_teste": comparacao["faixas"].to_dict("records"),
        "proximidade_teste": regra["teste"],
        "proximidade_faixas_teste": regra["faixas"].to_dict("records"),
    }
    METADADOS_PATH.write_text(
        json.dumps(metadados, indent=2, ensure_ascii=False, default=float), encoding="utf-8"
    )

    t, p = melhor["teste"], comparacao["teste"]
    print(f"\n=== TESTE: produto ({melhor['nome']}) vs. comparação ({comparacao['nome']}) ===")
    print(f"{'':<24}{'produto':>10}{'comparação':>12}")
    for chave, rotulo in (
        ("brier", "Brier (menor = melhor)"),
        ("brier_skill", "Brier skill"),
        ("pr_auc", "PR-AUC"),
        ("avisos_confirmados_pct", "Avisos confirmados"),
        ("avisos_falsos_por_mes", "Avisos falsos/mês"),
        ("antecedencia_mediana_h", "Antecedência (h)"),
    ):
        print(f"{rotulo:<24}{t[chave]:>10.2f}{p[chave]:>12.2f}")
    ic = intervalos
    print(
        f"\nIntervalos de {ic['nivel']:.0%} (teste reamostrado em {ic['blocos']} blocos de "
        f"{ic['bloco_dias']} dias):"
    )
    print(
        f"  Brier produto {ic['brier_produto'][0]:.3f}–{ic['brier_produto'][1]:.3f} | comparação "
        f"{ic['brier_regra'][0]:.3f}–{ic['brier_regra'][1]:.3f} | produto − comparação "
        f"{ic['diferenca_brier'][0]:+.3f} a {ic['diferenca_brier'][1]:+.3f} "
        f"(produto melhor em {ic['prob_produto_melhor_que_regra']:.0%} dos sorteios)"
    )
    for nome, _ in FAIXAS_CONFIANCA:
        a, b = ic[f"acerto_{nome}"]
        texto = "sem horas no teste" if pd.isna(a) else f"{a:.0%}–{b:.0%}"
        print(f"  Acerto da faixa {nome}: {texto}")
    for rotulo, r in (("produto", t), ("comparação", p)):
        a, b = r["avisos_confirmados_ic"]
        print(
            f"  Avisos confirmados {rotulo}: {r['avisos_confirmados']}/{r['avisos_emitidos']} "
            f"({a:.0%}–{b:.0%})"
        )
    print(
        f"\nInícios reais no teste: {t['eventos']} (contados pelo estado real, sem o atraso). "
        f"{t['positivos_ja_criticos_pct']:.0%} das horas calmas com alvo = 1 já estavam "
        "críticas de verdade (início ainda não publicado pelo ONS)."
    )
    print("\nFaixas de confiança do produto (teste):")
    print(melhor["faixas"].to_string(index=False, float_format=lambda v: f"{v:.2f}"))
    print(f"\nModelo: {MODELO_PATH} | Metadados: {METADADOS_PATH} | Gráfico: {grafico}")


if __name__ == "__main__":
    executar()

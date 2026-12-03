"""Treino do alerta de INÍCIO de período crítico em até 48h, com índice de confiança (V3).

Pergunta para a UBS: "está calmo agora; o período crítico vai começar nas próximas 48h?"
Resposta: probabilidade CALIBRADA + faixa (baixa / média / alta) + taxa de acerto
histórica da faixa.

Modelos:
    random_forest (produto)   -> escolhido entre as janelas "completo" e "ponderado";
    regressao_logistica       -> só comparação (o problema é linear?);
    proximidade               -> regra sem ML: quanto mais perto do limiar está a média
                                 de 24h, maior o risco. Também é calibrada, para a
                                 comparação ser justa.

Protocolo (nenhuma escolha olha o teste):
    1. Validação walk-forward dentro do treino: cada dobra treina só com o passado e
       prevê o bloco seguinte -> previsões "fora da amostra" (OOF), como em produção.
    2. Calibração transferida: na dobra k, o calibrador é ajustado nas dobras 1..k-1 e
       aplicado na k. A seleção da janela usa o Brier médio dessas dobras.
    3. Produto final: Random Forest treinado em todo o treino + calibrador ajustado em
       todas as previsões OOF + limiar de aviso (F1 nas OOF calibradas).
    4. Teste: Brier, curva de confiabilidade, taxa de acerto por faixa, avisos/mês.

    uv run python train.py
"""

import json
import logging

import joblib
import matplotlib
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.isotonic import IsotonicRegression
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

from config import (
    AGRUPAR_AVISOS_H,
    ARTIFACTS_DIR,
    CLEANING_HISTORY_PATH,
    COL_ALVO,
    COL_ESTADO,
    COL_TEMPO,
    COLUNAS_FORA_DO_MODELO,
    DATASET_PATH,
    EXPERIMENTO_MLFLOW,
    FAIXAS_CONFIANCA,
    FRACAO_INICIAL_CV,
    HORIZONTE_H,
    JANELA_ESTADO_H,
    LATENCIA_H,
    MEIA_VIDA_PESO_DIAS,
    METADADOS_PATH,
    METODO_CALIBRACAO,
    MODELO_PATH,
    MODELS_DIR,
    N_DOBRAS_VALIDACAO,
    PURGA_H,
    SEMENTE,
)

matplotlib.use("Agg")
import matplotlib.pyplot as plt

logging.getLogger("mlflow").setLevel(logging.WARNING)

COL_MEDIA_ESTADO = f"rs_termica_fossil_mw_media_{JANELA_ESTADO_H}h"
MODELO_PRODUTO = "random_forest"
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


def escore_proximidade(df: pd.DataFrame) -> np.ndarray:
    """Regra de referência: média de 24h atual (quanto maior, mais perto do limiar)."""
    return df[COL_MEDIA_ESTADO].to_numpy(dtype=float)


# ------------------------------------------------------------------ calibração
class Calibrador:
    """Transforma um escore (probabilidade do modelo ou MW da regra) em probabilidade."""

    def __init__(self, metodo: str = METODO_CALIBRACAO):
        self.metodo = metodo

    def fit(self, escore: np.ndarray, y: np.ndarray) -> "Calibrador":
        escore, y = np.asarray(escore, dtype=float), np.asarray(y, dtype=int)
        if self.metodo == "isotonica":
            self._modelo = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
            self._modelo.fit(escore, y)
        elif self.metodo == "sigmoide":
            self._centro, self._escala = float(np.mean(escore)), float(np.std(escore) or 1.0)
            self._modelo = LogisticRegression(C=1e6, max_iter=1000)
            self._modelo.fit(((escore - self._centro) / self._escala).reshape(-1, 1), y)
        else:
            msg = f"METODO_CALIBRACAO desconhecido: {self.metodo}"
            raise ValueError(msg)
        return self

    def predict(self, escore: np.ndarray) -> np.ndarray:
        escore = np.asarray(escore, dtype=float)
        if self.metodo == "isotonica":
            return self._modelo.predict(escore)
        x = ((escore - self._centro) / self._escala).reshape(-1, 1)
        return self._modelo.predict_proba(x)[:, 1]


def escolher_limiar_aviso(y: np.ndarray, prob: np.ndarray) -> float:
    """Limiar de probabilidade que maximiza F1 (com ~50% de positivos, F2 alertava sempre)."""
    precisao, recall, limiares = precision_recall_curve(y, prob)
    f1 = 2 * precisao[:-1] * recall[:-1] / np.clip(precisao[:-1] + recall[:-1], 1e-12, None)
    return float(limiares[int(np.argmax(f1))]) if len(limiares) else 0.5


def faixa_de(prob: np.ndarray) -> np.ndarray:
    nomes = np.array([nome for nome, _ in FAIXAS_CONFIANCA])
    cortes = np.array([corte for _, corte in FAIXAS_CONFIANCA][1:])
    return nomes[np.searchsorted(cortes, np.asarray(prob), side="right")]


# ------------------------------------------------------------------------ dados
def carregar_dados() -> tuple[pd.DataFrame, list[str], dict]:
    historico = json.loads(CLEANING_HISTORY_PATH.read_text(encoding="utf-8"))
    if historico.get("versao") != "V3":
        msg = "Dataset de versão antiga: rode `uv run python features.py` (V3)."
        raise ValueError(msg)
    df = pd.read_csv(DATASET_PATH, parse_dates=[COL_TEMPO]).sort_values(COL_TEMPO)
    features = [
        c for c in historico["features_modelo"] if c in df and c not in COLUNAS_FORA_DO_MODELO
    ]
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


def avaliar_oof(oof: pd.DataFrame) -> dict:
    """Calibração e limiar transferidos: dobra k usa só o que foi aprendido em 1..k-1."""
    linhas = []
    for k in sorted(oof["dobra"].unique()):
        passado, atual = oof[oof["dobra"] < k], oof[oof["dobra"] == k]
        if passado["y"].nunique() < 2 or atual["y"].nunique() < 2:
            continue
        cal = Calibrador().fit(passado["escore"], passado["y"])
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


# --------------------------------------------------------------------- métricas
def eventos_de_inicio(df: pd.DataFrame) -> pd.DatetimeIndex:
    """Horas em que o estado observado passa de calmo para crítico (hora a hora contígua)."""
    serie = df.set_index(COL_TEMPO)[COL_ESTADO]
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


def avaliar_teste(teste_calmo: pd.DataFrame, prob: np.ndarray, limiar: float, eventos) -> dict:
    y = teste_calmo[COL_ALVO].to_numpy(dtype=int)
    base = float(y.mean())
    brier = brier_score_loss(y, prob)
    return {
        "brier": brier,
        "brier_skill": 1 - brier / brier_score_loss(y, np.full(len(y), base)),
        "pr_auc": average_precision_score(y, prob),
        "pct_inicio": base,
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
    candidatos = [("proximidade", None, None)] + [
        (f"{nome}__{janela}", modelo, janela)
        for nome, modelo in modelos.items()
        for janela in JANELAS_TREINO
    ]

    resultados, oofs, curvas = [], [], {}
    for nome, modelo_base, janela in candidatos:
        oof = previsoes_oof(modelo_base, treino, features, janela)
        cv = avaliar_oof(oof)
        calibrador = Calibrador().fit(oof["escore"], oof["y"])
        limiar = escolher_limiar_aviso(oof["y"], calibrador.predict(oof["escore"]))

        if modelo_base is None:
            modelo, escore = None, escore_proximidade(teste_calmo)
        else:
            modelo = ajustar(modelo_base, calmas(treino), features, janela)
            escore = modelo.predict_proba(teste_calmo[features])[:, 1]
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
                    "calibracao": METODO_CALIBRACAO,
                    "limiar_aviso": round(limiar, 4),
                    "horizonte_h": HORIZONTE_H,
                    "latencia_ons_h": LATENCIA_H,
                    "limiar_mw": limiar_mw,
                    "n_atributos": len(features) if modelo is not None else 1,
                }
            )
            logar_metricas(m, "teste_")
            logar_metricas({k: v for k, v in cv.items() if k != "dobras"}, "cv_")
            caminho_faixas = ARTIFACTS_DIR / f"faixas_{nome}.csv"
            ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
            faixas.to_csv(caminho_faixas, index=False)
            mlflow.log_artifact(str(caminho_faixas))
            if hasattr(modelo, "feature_importances_"):
                caminho_imp = ARTIFACTS_DIR / f"importancias_{nome}.csv"
                pd.Series(
                    modelo.feature_importances_, index=features, name="importancia"
                ).sort_values(ascending=False).to_csv(caminho_imp, index_label="atributo")
                mlflow.log_artifact(str(caminho_imp))
            if modelo is not None:
                registrar_modelo_mlflow(modelo)

        resultados.append(
            {
                "nome": nome,
                "modelo": modelo,
                "calibrador": calibrador,
                "limiar": limiar,
                "cv": cv,
                "teste": m,
                "faixas": faixas,
            }
        )
        oofs.append(oof.assign(combinacao=nome))
        print(
            f"  {nome:<32} CV Brier {cv['brier']:.3f} (ref {cv['brier_referencia']:.3f}) "
            f"PR-AUC {cv['pr_auc']:.2f} || teste: Brier {m['brier']:.3f} "
            f"skill {m['brier_skill']:+.2f} | avisos {m['avisos_confirmados']}/"
            f"{m['avisos_emitidos']}, {m['avisos_falsos_por_mes']:.1f} falsos/mês"
        )

    # Seleção só com o treino: entre as janelas do Random Forest, menor Brier transferido
    rf = [r for r in resultados if r["nome"].startswith(MODELO_PRODUTO)]
    melhor = min(rf, key=lambda r: (r["cv"]["brier"], -r["cv"]["pr_auc"]))
    regra = resultados[0]
    print(f"\n-> Selecionado (sem olhar o teste): {melhor['nome']}")

    # Artefatos
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        [
            {
                "combinacao": r["nome"],
                "selecionado": r is melhor,
                **{f"cv_{k}": v for k, v in r["cv"].items() if k != "dobras"},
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
            "Random Forest (produto)": curvas[melhor["nome"]],
            "Regra de proximidade": curvas["proximidade"],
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
            "nome": melhor["nome"],
            "features": features,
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
        "criterio_selecao": "menor Brier médio na validação walk-forward (calibração transferida)",
        "calibracao": METODO_CALIBRACAO,
        "limiar_aviso": melhor["limiar"],
        "cv": melhor["cv"],
        "teste": melhor["teste"],
        "faixas_teste": faixas_app,
        "proximidade_teste": regra["teste"],
        "proximidade_faixas_teste": regra["faixas"].to_dict("records"),
    }
    METADADOS_PATH.write_text(
        json.dumps(metadados, indent=2, ensure_ascii=False, default=float), encoding="utf-8"
    )

    t, p = melhor["teste"], regra["teste"]
    print("\n=== TESTE: Random Forest calibrado vs. regra de proximidade calibrada ===")
    print(f"{'':<24}{'RF':>10}{'regra':>10}")
    for chave, rotulo in (
        ("brier", "Brier (menor = melhor)"),
        ("brier_skill", "Brier skill"),
        ("pr_auc", "PR-AUC"),
        ("avisos_confirmados_pct", "Avisos confirmados"),
        ("avisos_falsos_por_mes", "Avisos falsos/mês"),
        ("antecedencia_mediana_h", "Antecedência (h)"),
    ):
        print(f"{rotulo:<24}{t[chave]:>10.2f}{p[chave]:>10.2f}")
    print("\nFaixas de confiança do produto (teste):")
    print(melhor["faixas"].to_string(index=False, float_format=lambda v: f"{v:.2f}"))
    print(f"\nModelo: {MODELO_PATH} | Metadados: {METADADOS_PATH} | Gráfico: {grafico}")


if __name__ == "__main__":
    executar()

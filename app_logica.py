"""Regras do painel da UBS (V3), sem Streamlit: testáveis e usadas pelo registrar_previsao.py.

O app lê direto o produto do treino:
    models/modelo_alerta.joblib  -> modelo do produto, calibrador, atributos, limiar de aviso e
                                    faixas de confiança com o acerto medido no teste;
    models/alerta_metadata.json  -> métricas do teste (produto e regra de proximidade);
    data/processed/dataset_rs_alerta.csv + horas_recentes.csv -> horas a prever.

Nada aqui escolhe modelo, limiar ou faixa: tudo vem do train.py.

Foco do aviso à UBS (desde 14/12): possibilidade de CONCENTRAÇÃO de poluentes perto do
solo nas próximas 48h. Combina duas camadas:
    1. despacho (modelo): usinas de Candiota em período crítico ou com início provável;
    2. dispersão (previsão do tempo): horas previstas com condições desfavoráveis à
       dispersão (vento fraco, amplitude térmica alta, noite).
Risco ALTO = as duas juntas. Ver `nivel_exposicao`.

Avisos seguem a mesma definição do train.py: alertas a menos de AGRUPAR_AVISOS_H horas um
do outro formam um aviso só.
"""

import json
import re
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss

import calibracao
from calibracao import escore_modelo, faixa_de
from config import (
    AGRUPAR_AVISOS_H,
    ARTIFACTS_DIR,
    CLEANING_HISTORY_PATH,
    COL_ALVO,
    COL_ESTADO,
    COL_TEMPO,
    DATASET_PATH,
    HORAS_DESFAVORAVEIS_ALERTA,
    HORAS_RECENTES_PATH,
    HORIZONTE_H,
    JANELA_ESTADO_H,
    LATENCIA_H,
    METADADOS_PATH,
    MODELO_PATH,
    PREFIXO_DISPERSAO,
)

# Caminhos do config.py são relativos à raiz do repositório; aqui viram absolutos para o
# app funcionar mesmo se o streamlit for chamado de outra pasta.
RAIZ = Path(__file__).resolve().parent


def _na_raiz(caminho: Path) -> Path:
    return caminho if caminho.is_absolute() else RAIZ / caminho


ARQ_MODELO = _na_raiz(MODELO_PATH)
ARQ_METADADOS = _na_raiz(METADADOS_PATH)
ARQ_DATASET = _na_raiz(DATASET_PATH)
ARQ_RECENTES = _na_raiz(HORAS_RECENTES_PATH)
ARQ_HISTORICO = _na_raiz(CLEANING_HISTORY_PATH)
DIR_ARTEFATOS = _na_raiz(ARTIFACTS_DIR)
AUDITORIA_PATH = RAIZ / "auditoria" / "previsoes.csv"

COL_GERACAO = "candiota_termica_mw"
COL_MEDIA = f"{COL_GERACAO}_media_{JANELA_ESTADO_H}h"
COL_SEM_PREVISAO = "previsao_sem_dado"
COL_DISP_0A24 = f"{PREFIXO_DISPERSAO}horas_0a24h"
COL_DISP_24A48 = f"{PREFIXO_DISPERSAO}horas_24a48h"
CHAVES_PACOTE = {"modelo", "calibrador", "nome", "features", "limiar_aviso", "faixas", "limiar_mw"}

# Níveis do DESPACHO (modelo), do mais grave ao mais leve
NIVEL_CRITICO = "critico"
NIVEL_ALERTA = "alerta"
NIVEL_NORMAL = "normal"

# Dispersão prevista para as próximas 48h
DISP_DESFAVORAVEL = "desfavoravel"
DISP_FAVORAVEL = "favoravel"
DISP_SEM_PREVISAO = "sem_previsao"

# Risco de concentração de poluentes (o que a UBS vê primeiro)
EXPOSICAO_ALTA = "alta"
EXPOSICAO_MODERADA = "moderada"
EXPOSICAO_BAIXA = "baixa"


@dataclass(frozen=True)
class Nivel:
    codigo: str
    titulo: str
    cor: str
    resumo: str
    acoes: tuple[str, ...]


NIVEIS = {
    NIVEL_CRITICO: Nivel(
        NIVEL_CRITICO,
        "Período crítico em curso",
        "#B3261E",
        "Pelo último dado do ONS, a média de 24h da geração de Candiota está acima do limiar.",
        (
            "Manter o plano de reforço ativo.",
            "Acompanhar a procura por atendimentos respiratórios nos próximos 1 a 3 dias.",
            "Desmobilizar quando a média de 24h voltar abaixo do limiar.",
        ),
    ),
    NIVEL_ALERTA: Nivel(
        NIVEL_ALERTA,
        f"Alerta: período crítico pode começar em até {HORIZONTE_H}h",
        "#A8660A",
        "O modelo calibrado indica início provável nos próximos 2 dias.",
        (
            "Avisar a coordenação e a equipe dos próximos turnos.",
            "Conferir insumos para atendimento respiratório e escala.",
            "Orientar pacientes com doenças respiratórias crônicas acompanhados pela unidade.",
        ),
    ),
    NIVEL_NORMAL: Nivel(
        NIVEL_NORMAL,
        "Sem alerta",
        "#3E7C59",
        f"O modelo não indica início de período crítico nas próximas {HORIZONTE_H}h.",
        ("Rotina normal.",),
    ),
}

NIVEIS_EXPOSICAO = {
    EXPOSICAO_ALTA: Nivel(
        EXPOSICAO_ALTA,
        "Risco alto de concentração de poluentes",
        "#B3261E",
        "As usinas de Candiota estão (ou devem entrar) em período crítico e a previsão do "
        "tempo indica atmosfera que não dispersa. Em dias assim, o SO₂ medido em Candiota foi "
        "maior do que nos dias de risco baixo.",
        (
            "Avisar a coordenação e a equipe dos próximos turnos.",
            "Conferir insumos para atendimento respiratório e escala.",
            # Horário medido na Estação Seival (Passo 15b): nos dias de risco alto, o SO2 sobe
            # às 10h e cai depois das 17h; à noite fica baixo.
            "Orientar pacientes com doenças respiratórias crônicas a evitar esforço ao ar livre "
            "entre 10h e 17h, quando o SO₂ medido costuma ser maior.",
            "Acompanhar a procura por atendimentos respiratórios nos próximos 1 a 3 dias.",
        ),
    ),
    EXPOSICAO_MODERADA: Nivel(
        EXPOSICAO_MODERADA,
        "Risco moderado de concentração de poluentes",
        "#A8660A",
        "As usinas de Candiota estão (ou devem entrar) em período crítico, mas a previsão "
        "do tempo não indica atmosfera desfavorável à dispersão.",
        (
            "Avisar a coordenação: emissão alta prevista.",
            "Manter atenção aos atendimentos respiratórios, sem reforço de escala.",
            "Conferir de novo quando a previsão do tempo for atualizada.",
        ),
    ),
    EXPOSICAO_BAIXA: Nivel(
        EXPOSICAO_BAIXA,
        "Risco baixo de concentração de poluentes",
        "#3E7C59",
        f"O modelo não indica período crítico das usinas de Candiota nas próximas {HORIZONTE_H}h.",
        ("Rotina normal.",),
    ),
}

# Índice de confiança: rótulo e cor de cada faixa (os cortes vêm do pacote do modelo)
FAIXAS_VISUAL = {
    "baixa": ("Baixa", "#3E7C59"),
    "media": ("Média", "#A8660A"),
    "alta": ("Alta", "#B3261E"),
}
DISPERSAO_VISUAL = {
    DISP_DESFAVORAVEL: ("Desfavorável", "#2F4B7C"),
    DISP_FAVORAVEL: ("Favorável", "#7FA3B0"),
    DISP_SEM_PREVISAO: ("Sem previsão", "#8A949A"),
}


# ------------------------------------------------------------------ modelo e dados
class ArquivosFaltando(FileNotFoundError):
    def __init__(self, faltando: list[Path]):
        self.faltando = faltando
        super().__init__("Arquivos ausentes: " + ", ".join(str(p) for p in faltando))


def conferir_arquivos() -> None:
    faltando = [
        p for p in (ARQ_MODELO, ARQ_METADADOS, ARQ_DATASET, ARQ_HISTORICO) if not p.exists()
    ]
    if faltando:
        raise ArquivosFaltando(faltando)


def carregar_modelo(caminho: Path = ARQ_MODELO) -> dict:
    """Abre models/modelo_alerta.joblib e confere se é o pacote da V3 com este config.py."""
    # Modelos salvos antes de o Calibrador ir para calibracao.py ficaram como
    # `__main__.Calibrador` (o train.py roda como script). O alias permite abri-los.
    import __main__

    if not hasattr(__main__, "Calibrador"):
        __main__.Calibrador = calibracao.Calibrador

    pacote = joblib.load(caminho)
    if not isinstance(pacote, dict) or not set(pacote) >= CHAVES_PACOTE:
        msg = f"{caminho} não é o pacote do train.py V3 (faltam chaves)."
        raise ValueError(msg)
    problemas = []
    if pacote.get("horizonte_h") != HORIZONTE_H:
        problemas.append(f"horizonte {pacote.get('horizonte_h')}h (config: {HORIZONTE_H}h)")
    if pacote.get("latencia_dados_ons_h") != LATENCIA_H:
        problemas.append(
            f"atraso do ONS {pacote.get('latencia_dados_ons_h')}h (config: {LATENCIA_H}h)"
        )
    if problemas:
        msg = f"{caminho} foi treinado com outro config.py: {'; '.join(problemas)}. Rode train.py."
        raise ValueError(msg)
    return pacote


def carregar_metadados(caminho: Path = ARQ_METADADOS) -> dict:
    return json.loads(caminho.read_text(encoding="utf-8"))


def carregar_historico(caminho: Path = ARQ_HISTORICO) -> dict:
    return json.loads(caminho.read_text(encoding="utf-8"))


def carregar_horas(
    caminho_dataset: Path = ARQ_DATASET, caminho_recentes: Path = ARQ_RECENTES
) -> tuple[pd.DataFrame, pd.DataFrame]:
    dataset = pd.read_csv(caminho_dataset, parse_dates=[COL_TEMPO]).sort_values(COL_TEMPO)
    if caminho_recentes.exists():
        recentes = pd.read_csv(caminho_recentes, parse_dates=[COL_TEMPO]).sort_values(COL_TEMPO)
    else:
        recentes = dataset.iloc[0:0].copy()
    return dataset.reset_index(drop=True), recentes.reset_index(drop=True)


def cortes_faixas(pacote: dict) -> tuple[tuple[str, float], ...]:
    return tuple((f["faixa"], float(f["prob_minima"])) for f in pacote["faixas"])


def prever(pacote: dict, horas: pd.DataFrame) -> pd.DataFrame:
    """Probabilidade calibrada, faixa e alerta de cada hora (só horas calmas)."""
    faltando = [c for c in pacote["features"] if c not in horas]
    if faltando:
        msg = f"Os dados não têm atributos do modelo: {faltando[:5]}. Rode features.py e train.py."
        raise ValueError(msg)
    calma = (horas[COL_ESTADO] == 0).to_numpy()
    prob = np.full(len(horas), np.nan)
    escore = np.full(len(horas), np.nan)
    if calma.any():
        escore[calma] = escore_modelo(pacote["modelo"], horas.loc[calma, pacote["features"]])
        prob[calma] = pacote["calibrador"].predict(escore[calma])
    faixa = np.where(calma, faixa_de(np.nan_to_num(prob), cortes_faixas(pacote)), "")
    return pd.DataFrame(
        {
            "escore_modelo": escore,
            "prob": prob,
            "faixa": faixa,
            "alerta": calma & (np.nan_to_num(prob) >= pacote["limiar_aviso"]),
        },
        index=horas.index,
    )


# ------------------------------------------------------- dispersão e exposição
def classificar_dispersao(horas_0a24: pd.Series, horas_24a48: pd.Series) -> np.ndarray:
    """Dispersão prevista para as próximas 48h a partir das horas desfavoráveis previstas.

    Desfavorável: alguma janela com >= HORAS_DESFAVORAVEIS_ALERTA horas desfavoráveis
    (basta uma janela conhecida). Favorável: as duas conhecidas e abaixo do corte.
    """
    h0 = pd.to_numeric(horas_0a24, errors="coerce")
    h1 = pd.to_numeric(horas_24a48, errors="coerce")
    desfavoravel = (h0 >= HORAS_DESFAVORAVEIS_ALERTA) | (h1 >= HORAS_DESFAVORAVEIS_ALERTA)
    conhecida = h0.notna() & h1.notna()
    return np.select(
        [desfavoravel, conhecida], [DISP_DESFAVORAVEL, DISP_FAVORAVEL], default=DISP_SEM_PREVISAO
    )


def nivel_exposicao(nivel_despacho: pd.Series, dispersao: pd.Series) -> np.ndarray:
    """Risco de concentração de poluentes = despacho × dispersão.

    ALTA:     usinas em período crítico (ou alerta de início) E dispersão desfavorável;
    MODERADA: usinas em período crítico (ou alerta) e dispersão favorável ou sem previsão;
    BAIXA:    sem período crítico nem alerta (a dispersão aparece como informação).
    """
    emitindo = pd.Series(nivel_despacho).isin([NIVEL_CRITICO, NIVEL_ALERTA]).to_numpy()
    desfavoravel = pd.Series(dispersao).to_numpy() == DISP_DESFAVORAVEL
    return np.select(
        [emitindo & desfavoravel, emitindo],
        [EXPOSICAO_ALTA, EXPOSICAO_MODERADA],
        default=EXPOSICAO_BAIXA,
    )


def serie_real(tempos: pd.Series, conhecida: pd.Series, latencia_h: int) -> pd.Series:
    """Valor real em t = valor conhecido em t + L (o ONS publica com L horas de atraso).

    Só para avaliar e desenhar o que aconteceu; nunca entra no modelo. Nas últimas L
    horas fica vazio: o ONS ainda não publicou.
    """
    if latencia_h == 0:
        return conhecida.reset_index(drop=True)
    serie = pd.Series(conhecida.to_numpy(), index=pd.DatetimeIndex(tempos))
    alvo = pd.DatetimeIndex(tempos) + pd.Timedelta(hours=latencia_h)
    return pd.Series(serie.reindex(alvo).to_numpy())


def montar_linha_do_tempo(
    pacote: dict, dataset: pd.DataFrame, recentes: pd.DataFrame
) -> pd.DataFrame:
    """Uma linha por hora do teste + horas recentes, com a previsão feita em cada hora."""
    teste = dataset[dataset["conjunto"] == "teste"]
    rec = recentes[recentes[COL_TEMPO] > teste[COL_TEMPO].max()]
    tudo = (
        pd.concat([teste.assign(recente=False), rec.assign(recente=True)], ignore_index=True)
        .sort_values(COL_TEMPO)
        .reset_index(drop=True)
    )
    if COL_ALVO not in tudo:
        tudo[COL_ALVO] = np.nan
    previsao = prever(pacote, tudo)

    latencia = int(pacote.get("latencia_dados_ons_h", LATENCIA_H))
    media_real = serie_real(tudo[COL_TEMPO], tudo[COL_MEDIA], latencia)
    estado_real = (media_real > pacote["limiar_mw"]).astype(float).where(media_real.notna())
    sem_previsao = tudo[COL_SEM_PREVISAO] if COL_SEM_PREVISAO in tudo else pd.Series(1, tudo.index)
    vazio = pd.Series(np.nan, index=tudo.index)
    disp_0a24 = tudo.get(COL_DISP_0A24, vazio)
    disp_24a48 = tudo.get(COL_DISP_24A48, vazio)
    linha = pd.DataFrame(
        {
            "din_instante": tudo[COL_TEMPO],
            "geracao_mw": serie_real(tudo[COL_TEMPO], tudo[COL_GERACAO], latencia).round(1),
            "media_24h_mw": media_real.round(1),
            "geracao_conhecida_mw": tudo[COL_GERACAO].round(1),
            "media_24h_conhecida_mw": tudo[COL_MEDIA].round(1),
            "estado_real": estado_real,
            "estado_critico": tudo[COL_ESTADO].astype(int),
            "alvo": tudo[COL_ALVO],
            "recente": tudo["recente"].astype(bool),
            "previsao_tempo": sem_previsao.fillna(1).astype(int) == 0,
            "disp_horas_0a24h": disp_0a24,
            "disp_horas_24a48h": disp_24a48,
            "dispersao": classificar_dispersao(disp_0a24, disp_24a48),
        }
    )
    linha = pd.concat([linha, previsao], axis=1)
    linha["inicio_real"] = linha["din_instante"].isin(
        eventos_de_mudanca(linha["din_instante"], estado_real, partida=0)
    )
    linha["nivel"] = np.select(
        [linha["estado_critico"] == 1, linha["alerta"]],
        [NIVEL_CRITICO, NIVEL_ALERTA],
        default=NIVEL_NORMAL,
    )
    linha["exposicao"] = nivel_exposicao(linha["nivel"], linha["dispersao"])
    return linha


def conferir_com_metadados(
    linha: pd.DataFrame, pacote: dict, metadados: dict, historico: dict
) -> list[str]:
    """Compara o que o app calcula com o que o train.py reportou. Lista vazia = tudo certo.

    Pega o caso de 02/12: dataset regerado sem retreinar (ou o contrário).
    """
    problemas = []
    if metadados.get("selecionado") != pacote["nome"]:
        problemas.append(f"metadados de {metadados.get('selecionado')} e modelo {pacote['nome']}")
    if abs(historico.get("limiar_acionamento_critico_mw", np.nan) - pacote["limiar_mw"]) > 1e-6:
        problemas.append(
            f"limiar do dataset {historico.get('limiar_acionamento_critico_mw')} MWmed e do "
            f"modelo {pacote['limiar_mw']} MWmed"
        )
    avaliaveis = linha[(linha["estado_critico"] == 0) & linha["alvo"].notna() & ~linha["recente"]]
    if avaliaveis.empty:
        problemas.append("nenhuma hora calma de teste para conferir")
    else:
        brier = brier_score_loss(avaliaveis["alvo"].astype(int), avaliaveis["prob"])
        esperado = metadados.get("teste", {}).get("brier")
        if esperado is None or abs(brier - esperado) > 1e-6:
            problemas.append(f"Brier no teste {brier:.4f} (treino reportou {esperado})")
    return problemas


# ------------------------------------------------------------------- eventos
def eventos_de_mudanca(tempos: pd.Series, estado: pd.Series, partida: int) -> pd.DatetimeIndex:
    """Horas em que o estado sai de `partida` (hora a hora contígua)."""
    tempos = pd.Series(pd.to_datetime(tempos).to_numpy())
    estado = pd.Series(estado.to_numpy())
    contigua = tempos.diff() == pd.Timedelta(hours=1)
    mudou = (estado.shift(1) == partida) & (estado == 1 - partida) & contigua
    return pd.DatetimeIndex(tempos[mudou.to_numpy()])


def episodios_de_aviso(
    tempos_alerta: pd.Series,
    eventos: pd.DatetimeIndex,
    horizonte_h: int = HORIZONTE_H,
    agrupar_h: int = AGRUPAR_AVISOS_H,
) -> pd.DataFrame:
    """Agrupa horas de alerta em avisos e marca quais se confirmaram."""
    colunas = ["inicio", "ultimo_alerta", "horas_em_alerta", "confirmado", "inicio_real"]
    alertas = pd.Series(pd.to_datetime(tempos_alerta).sort_values().to_numpy())
    if alertas.empty:
        return pd.DataFrame(columns=[*colunas, "antecedencia_h"])
    grupo = (alertas.diff() > pd.Timedelta(hours=agrupar_h)).cumsum()
    linhas = []
    for _, horas in alertas.groupby(grupo):
        ini, ult = horas.min(), horas.max()
        janela = eventos[(eventos > ini) & (eventos <= ult + pd.Timedelta(hours=horizonte_h))]
        linhas.append(
            {
                "inicio": ini,
                "ultimo_alerta": ult,
                "horas_em_alerta": len(horas),
                "confirmado": len(janela) > 0,
                "inicio_real": janela.min() if len(janela) else pd.NaT,
            }
        )
    ep = pd.DataFrame(linhas, columns=colunas)
    ep["antecedencia_h"] = (ep["inicio_real"] - ep["inicio"]).dt.total_seconds() / 3600
    return ep


# ---------------------------------------------------------------- painel
def nivel_da_hora(linha: pd.Series) -> Nivel:
    return NIVEIS[linha["nivel"]]


def exposicao_da_hora(linha: pd.Series) -> Nivel:
    return NIVEIS_EXPOSICAO[linha["exposicao"]]


def rotulo_dispersao(codigo: str) -> str:
    return DISPERSAO_VISUAL.get(codigo, (codigo, "#7F8C8D"))[0]


def cor_dispersao(codigo: str) -> str:
    return DISPERSAO_VISUAL.get(codigo, (codigo, "#7F8C8D"))[1]


def _horas_txt(valor) -> str:
    return "—" if pd.isna(valor) else f"{int(valor)}h"


def _contagem_horas(valor) -> str:
    """Quantidade de horas por extenso: "7h" parecia horário (7 da manhã) no cartão."""
    if pd.isna(valor):
        return "sem previsão"
    n = int(valor)
    return "nenhuma hora" if n == 0 else f"{n} hora{'s' if n > 1 else ''}"


def texto_dispersao(linha: pd.Series) -> str:
    """Frase sobre a dispersão prevista mostrada à UBS (com as horas desfavoráveis)."""
    h0, h1 = linha["disp_horas_0a24h"], linha["disp_horas_24a48h"]
    if linha["dispersao"] == DISP_SEM_PREVISAO:
        return (
            "A previsão do tempo para as próximas 48h não está disponível: não dá para dizer "
            "se a atmosfera vai dispersar a poluição."
        )
    detalhe = (
        f"horas previstas com condições desfavoráveis à dispersão: {_horas_txt(h0)} nas "
        f"próximas 24h e {_horas_txt(h1)} entre 24h e 48h"
    )
    if linha["dispersao"] == DISP_DESFAVORAVEL:
        return (
            f"Atmosfera prevista **desfavorável** à dispersão ({detalhe}). Com vento fraco e "
            "noites de céu limpo, o ar se mistura menos."
        )
    return f"Atmosfera prevista **favorável** à dispersão ({detalhe})."


def resumo_exposicao(linha: pd.Series) -> str:
    """Frase do risco de concentração, ajustada à dispersão prevista."""
    base = NIVEIS_EXPOSICAO[linha["exposicao"]].resumo
    if linha["exposicao"] == EXPOSICAO_BAIXA and linha["dispersao"] == DISP_DESFAVORAVEL:
        return (
            "As usinas de Candiota seguem sem período crítico previsto. A atmosfera vai "
            "dispersar pouco, mas em dias assim o SO₂ medido em Candiota não foi maior."
        )
    if linha["exposicao"] == EXPOSICAO_MODERADA and linha["dispersao"] == DISP_SEM_PREVISAO:
        return (
            "As usinas de Candiota estão (ou devem entrar) em período crítico, e não há previsão "
            "do tempo para saber se a poluição vai se dispersar."
        )
    return base


def acoes_exposicao(linha: pd.Series) -> tuple[str, ...]:
    """Ações sugeridas à UBS para o risco da hora."""
    return NIVEIS_EXPOSICAO[linha["exposicao"]].acoes


TITULO_RISCO = {
    EXPOSICAO_ALTA: "Risco alto",
    EXPOSICAO_MODERADA: "Risco moderado",
    EXPOSICAO_BAIXA: "Risco baixo",
}


def termos_equacao(linha: pd.Series, limiar_mw: float) -> dict[str, dict[str, str]]:
    """Textos e cores da equação Usinas × Atmosfera = Risco.

    Usados pelo app (Streamlit) e pela página do celular (gerar_pwa.py), para os dois
    dizerem exatamente a mesma coisa.
    """
    nivel = NIVEIS[linha["nivel"]]
    usinas_valor = {
        NIVEL_CRITICO: "Período crítico em curso",
        NIVEL_ALERTA: f"Período crítico pode começar em até {HORIZONTE_H}h",
    }.get(nivel.codigo, "Sem período crítico previsto")
    usinas_nota = (
        f"Média de 24h: {linha['media_24h_conhecida_mw']:.0f} MWmed, para um limiar de "
        f"{limiar_mw:.0f} MWmed."
    )
    if pd.notna(linha["prob"]):
        usinas_nota += f" Chance de início em {HORIZONTE_H}h: {linha['prob']:.0%}."

    atmosfera_valor = {
        DISP_DESFAVORAVEL: "Dispersão ruim prevista",
        DISP_FAVORAVEL: "Boa dispersão prevista",
    }.get(linha["dispersao"], "Sem previsão do tempo")
    if linha["dispersao"] == DISP_SEM_PREVISAO:
        atmosfera_nota = "Não dá para dizer se a poluição vai se dispersar."
    else:
        atmosfera_nota = (
            "Tempo de ar parado (noite, vento fraco e céu limpo): "
            f"{_contagem_horas(linha['disp_horas_0a24h'])} nas primeiras 24h da previsão e "
            f"{_contagem_horas(linha['disp_horas_24a48h'])} nas 24h seguintes. A dispersão é "
            f"considerada ruim a partir de {HORAS_DESFAVORAVEIS_ALERTA} horas em um desses "
            "períodos."
        )

    risco = NIVEIS_EXPOSICAO[linha["exposicao"]]
    return {
        "usinas": {
            "rotulo": "Usinas de Candiota",
            "valor": usinas_valor,
            "nota": usinas_nota,
            "cor": nivel.cor,
        },
        "atmosfera": {
            "rotulo": "Atmosfera",
            "valor": atmosfera_valor,
            "nota": atmosfera_nota,
            "cor": cor_dispersao(linha["dispersao"]),
        },
        "risco": {
            "rotulo": f"Concentração de poluentes perto do solo, próximas {HORIZONTE_H}h",
            "valor": TITULO_RISCO[linha["exposicao"]],
            "nota": resumo_exposicao(linha),
            "cor": risco.cor,
        },
    }


def rotulo_faixa(faixa: str) -> str:
    return FAIXAS_VISUAL.get(faixa, (faixa.capitalize(), "#7F8C8D"))[0]


def cor_faixa(faixa: str) -> str:
    return FAIXAS_VISUAL.get(faixa, (faixa, "#7F8C8D"))[1]


def info_faixa(pacote: dict, faixa: str) -> dict:
    return next((f for f in pacote["faixas"] if f["faixa"] == faixa), {})


def texto_acerto_faixa(pacote: dict, faixa: str) -> str:
    """Frase mostrada à UBS: o acerto medido da faixa, não a probabilidade bruta."""
    info = info_faixa(pacote, faixa)
    acerto, horas = info.get("acerto_teste_pct"), info.get("horas_teste", 0)
    nome = rotulo_faixa(faixa).upper()
    if acerto is None or pd.isna(acerto) or not horas:
        return f"O índice {nome} não apareceu no período de teste: ainda não há taxa de acerto."
    return (
        f"Nos testes, quando o índice foi {nome}, o período crítico começou em até "
        f"{HORIZONTE_H}h em **{acerto:.0%}** das vezes ({horas} horas avaliadas)."
    )


def ultimo_alerta_ate(df: pd.DataFrame, t: pd.Timestamp) -> pd.Timestamp | None:
    passado = df.loc[(df["din_instante"] <= t) & df["alerta"], "din_instante"]
    return None if passado.empty else passado.max()


def inicio_do_aviso_ativo(df: pd.DataFrame, t: pd.Timestamp) -> pd.Timestamp | None:
    """Primeira hora do aviso em curso em t (só olha o passado)."""
    passado = df.loc[(df["din_instante"] <= t) & df["alerta"], "din_instante"]
    if passado.empty or passado.max() != t:
        return None
    quebras = passado.diff() > pd.Timedelta(hours=AGRUPAR_AVISOS_H)
    inicios = passado[quebras | (passado.index == passado.index[0])]
    return inicios.max()


def importancias(pacote: dict, n: int = 15) -> pd.DataFrame:
    """Importância (Random Forest) ou coeficiente padronizado (regressão logística).

    No coeficiente, o sinal importa: positivo aumenta o risco, negativo diminui.
    """
    modelo = pacote["modelo"]
    if hasattr(modelo, "feature_importances_"):
        serie = pd.Series(modelo.feature_importances_, index=pacote["features"])
    elif hasattr(modelo, "steps") and hasattr(modelo.steps[-1][1], "coef_"):
        serie = pd.Series(modelo.steps[-1][1].coef_[0], index=pacote["features"])
    else:
        return pd.DataFrame(columns=["atributo", "valor"])
    ordem = serie.abs().sort_values(ascending=False).index[:n]
    return serie[ordem].rename_axis("atributo").reset_index(name="valor")


# ------------------------------------------------- nomes legíveis das variáveis
_ROTULOS_BASE = {
    "candiota_termica_mw": "Geração Candiota",
    "sul_eolica_mw": "Geração eólica Sul",
    "sul_hidraulica_mw": "Geração hidráulica Sul",
    "sul_cmo_r_mwh": "CMO Sul",
    "rs_temp_media_c": "Temperatura em Candiota",
    "rs_vento_medio_kmh": "Vento em Candiota",
}
_ROTULOS_PREVISAO = {
    "temp_termico_c": "Temperatura prevista em Candiota",
    "chuva_mm_h": "Chuva prevista",
    "vento100_eolico_kmh": "Vento previsto nos parques eólicos",
    "vento10_termico_kmh": "Vento de superfície previsto em Candiota",
}
_ROTULOS_SIMPLES = {
    "hora": "Hora do dia",
    "dia_semana": "Dia da semana",
    "mes": "Mês",
    "fim_de_semana": "Fim de semana",
    "feriado": "Feriado",
    "feriados_proximos_2d": "Feriados nos próximos 2 dias",
    "dias_uteis_proximos_2d": "Dias úteis nos próximos 2 dias",
    "sazonal_sen": "Época do ano (seno)",
    "sazonal_cos": "Época do ano (cosseno)",
    "horas_no_estado_atual": "Horas desde a última mudança de estado",
    "previsao_sem_dado": "Previsão do tempo indisponível",
    "rs_indice_inversao_termica": "Índice de dispersão desfavorável",
    "rs_amplitude_termica_24h": "Amplitude térmica 24h em Candiota",
}


# Séries diárias do ONS: prefixo do features.py + nome da coluna original do ONS
# (ex.: sul_ena_ena_bruta_regiao_mwmed, sul_ear_ear_verif_subsistema_percentual)
_ROTULOS_DIARIOS = {
    "sul_ena_": "ENA Sul (chuva nos rios)",
    "sul_ear_": "EAR Sul (reservatórios)",
    "sul_carga_": "Carga Sul",
}
_PALAVRAS_DIARIAS = {
    "bruta": "bruta",
    "armazenavel": "armazenável",
    "verif": "verificada",
    "max": "máxima",
    "mwmed": "MWmed",
    "mwmes": "MWmês",
    "percentual": "%",
    "percentualmlt": "% da média histórica",
    "cargaenergiamwmed": "MWmed",
}
_PALAVRAS_IGNORADAS = {"ena", "ear", "val", "regiao", "subsistema", "sul", "s", "id"}
_ROTULOS_SIMPLES |= {
    "sul_solar_mw": "Geração solar Sul (último dado)",
    "sul_biomassa_mw": "Geração a biomassa Sul (último dado)",
    "rs_temp_min_c": "Temperatura mínima em Candiota",
    "rs_umidade_media_pct": "Umidade em Candiota",
    "rs_pressao_hpa": "Pressão atmosférica em Candiota",
}


def _rotulo_diario(nome: str) -> str | None:
    for prefixo, rotulo in _ROTULOS_DIARIOS.items():
        if nome.startswith(prefixo):
            partes = nome.removeprefix(prefixo).split("_")
            detalhe = [_PALAVRAS_DIARIAS.get(p, p) for p in partes if p not in _PALAVRAS_IGNORADAS]
            return f"{rotulo}: {', '.join(detalhe)}" if detalhe else rotulo
    return None


def rotulo_atributo(nome: str) -> str:
    """Traduz o nome técnico do atributo para o painel (fallback: o próprio nome)."""
    if nome in _ROTULOS_SIMPLES:
        return _ROTULOS_SIMPLES[nome]
    if rotulo := _rotulo_diario(nome):
        return rotulo
    if m := re.fullmatch(r"prev_(.+)_(\d+)a(\d+)h", nome):
        rotulo = _ROTULOS_PREVISAO.get(m.group(1), m.group(1).replace("_", " "))
        return f"{rotulo}, {m.group(2)}–{m.group(3)}h à frente"
    for base, rotulo in _ROTULOS_BASE.items():
        if nome == base:
            return f"{rotulo} (último dado)"
        if m := re.fullmatch(rf"{base}_lag_?(\d+)h?", nome):
            return f"{rotulo} há {m.group(1)}h"
        if m := re.fullmatch(rf"{base}_media_(\d+)h", nome):
            return f"{rotulo}, média {m.group(1)}h"
        if m := re.fullmatch(rf"{base}_delta_(\d+)h", nome):
            return f"{rotulo}, variação em {m.group(1)}h"
        if m := re.fullmatch(rf"{base}_media_(\d+)h_delta_(\d+)h", nome):
            return f"{rotulo}, média {m.group(1)}h: variação em {m.group(2)}h"
    return nome.replace("_", " ")


# ------------------------------------------------------- auditoria prospectiva
# Cada execução do registrar_previsao.py acrescenta a previsão atual a este arquivo, ANTES
# de o resultado existir. Depois que o ONS publica o período, a auditoria compara com o
# real. O arquivo é pequeno, sem dado pessoal, e deve ser versionado: o horário do commit
# prova que a previsão foi feita antes do resultado.
COLUNAS_AUDITORIA_ATE_11_12 = [
    "feita_em",
    "hora_dados",
    "ultimo_dado_ons",
    "valida_ate",
    "latencia_ons_h",
    "nivel",
    "alerta",
    "probabilidade",
    "faixa",
    "limiar_aviso",
    "estado_conhecido",
    "previsao_tempo",
    "modelo",
    "modelo_sha",
]
# Desde 14/12: risco de concentração e dispersão prevista também são registrados.
COLUNAS_AUDITORIA = [
    *COLUNAS_AUDITORIA_ATE_11_12,
    "exposicao",
    "dispersao",
    "horas_desfavoraveis_0a24h",
    "horas_desfavoraveis_24a48h",
]


def registrar_previsao(registro: dict, caminho: Path = AUDITORIA_PATH) -> bool:
    """Acrescenta a previsão ao registro; ignora se a mesma hora/modelo já foi registrada.

    Um arquivo com as colunas de até 11/12 ganha as colunas novas (vazias nas linhas
    antigas); nenhum valor já registrado muda.
    """
    caminho.parent.mkdir(parents=True, exist_ok=True)
    novo = pd.DataFrame([{c: registro.get(c) for c in COLUNAS_AUDITORIA}])
    if caminho.exists():
        atual = pd.read_csv(caminho, dtype=str, keep_default_na=False)
        if list(atual.columns) == COLUNAS_AUDITORIA_ATE_11_12:
            atual = atual.reindex(columns=COLUNAS_AUDITORIA, fill_value="")
            atual.to_csv(caminho, index=False)
        elif list(atual.columns) != COLUNAS_AUDITORIA:
            msg = (
                f"{caminho} tem colunas de outra versão: {list(atual.columns)}. Renomeie o "
                "arquivo antigo (ex.: previsoes_v2.csv) para começar o registro da V3."
            )
            raise ValueError(msg)
        repetida = (atual["hora_dados"] == str(registro["hora_dados"])) & (
            atual["modelo_sha"] == str(registro["modelo_sha"])
        )
        if repetida.any():
            return False
        novo.to_csv(caminho, mode="a", header=False, index=False)
    else:
        novo.to_csv(caminho, index=False)
    return True


def auditar_previsoes(registro: pd.DataFrame, df: pd.DataFrame) -> pd.DataFrame:
    """Compara cada previsão registrada com o que aconteceu de fato.

    Resultado (só para previsões feitas em hora calma, que é quando o modelo atua):
        acerto: alerta e houve período crítico | sem alerta e não houve
        falso alarme: alerta e não houve
        não avisou: sem alerta e houve
        aguardando: o ONS ainda não publicou toda a janela da previsão
        já crítico: o estado conhecido já era crítico (o modelo de início não se aplica)
        fora do prazo: registrada depois do fim da própria janela (não conta como previsão)
    """
    reg = registro.copy()
    for col in ("feita_em", "hora_dados", "valida_ate"):
        reg[col] = pd.to_datetime(reg[col], format="ISO8601")
    reg["alerta"] = reg["alerta"].astype(str).str.lower().isin({"true", "1"})
    reg["estado_conhecido"] = pd.to_numeric(reg["estado_conhecido"], errors="coerce")

    conhecido_ate = df.loc[df["estado_real"].notna(), "din_instante"].max()
    criticas = df.loc[df["estado_real"] == 1, "din_instante"]

    resultados, houve_lista = [], []
    for _, p in reg.iterrows():
        houve = bool(((criticas > p["hora_dados"]) & (criticas <= p["valida_ate"])).any())
        if p["feita_em"] >= p["valida_ate"]:
            resultado = "fora do prazo"
            houve = None
        elif p["estado_conhecido"] == 1:
            resultado = "já crítico"
        elif pd.isna(conhecido_ate) or p["valida_ate"] > conhecido_ate:
            resultado = "aguardando"
            houve = None
        elif p["alerta"]:
            resultado = "acerto" if houve else "falso alarme"
        else:
            resultado = "não avisou" if houve else "acerto"
        resultados.append(resultado)
        houve_lista.append(houve)
    reg["houve_periodo_critico"] = houve_lista
    reg["resultado"] = resultados
    return reg

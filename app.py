"""Painel de alerta para as UBSs do RS (Streamlit, V3).

Foco (desde 14/12): avisar a UBS sobre a possibilidade de CONCENTRAÇÃO de poluentes perto do
solo nas próximas 48h = usinas de Candiota emitindo (modelo de despacho) × atmosfera que não
dispersa (previsão do tempo).

Lê direto o produto do treino (models/modelo_alerta.joblib) e os dados do features.py.
Rodar: `uv run streamlit run app.py` (depois de `features.py` e `train.py`).

Páginas:
    Previsão atual -> a hora mais recente com dados: risco de concentração de poluentes,
                      dispersão prevista, alerta de início do período crítico em até 48h,
                      probabilidade calibrada, faixa de confiança e acerto histórico da faixa;
    Simulação      -> qualquer hora do período de teste, com o que se sabia naquele momento
                      (o "que aconteceu depois" só aparece quando pedido, separado e marcado);
    Linha do tempo -> avisos emitidos, confirmados, falsos e em aberto;
    Auditoria      -> previsões registradas antes do resultado e conferidas depois;
    Sobre o modelo -> resultados no teste, faixas, camada de dispersão, variáveis e limitações.
"""

import hashlib
from datetime import datetime, time, timedelta

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from app_logica import (
    ARQ_DATASET,
    ARQ_METADADOS,
    ARQ_MODELO,
    ARQ_RECENTES,
    AUDITORIA_PATH,
    DIR_ARTEFATOS,
    DISPERSAO_VISUAL,
    FAIXAS_VISUAL,
    NIVEIS,
    NIVEIS_EXPOSICAO,
    NIVEL_ALERTA,
    NIVEL_CRITICO,
    ArquivosFaltando,
    acoes_exposicao,
    auditar_previsoes,
    carregar_historico,
    carregar_horas,
    carregar_metadados,
    carregar_modelo,
    conferir_arquivos,
    conferir_com_metadados,
    cor_faixa,
    episodios_de_aviso,
    importancias,
    inicio_do_aviso_ativo,
    montar_linha_do_tempo,
    nivel_da_hora,
    rotulo_atributo,
    rotulo_dispersao,
    rotulo_faixa,
    termos_equacao,
    texto_acerto_faixa,
    ultimo_alerta_ate,
)
from config import (
    AGRUPAR_AVISOS_H,
    AMPLITUDE_ALTA_C,
    HORAS_DESFAVORAVEIS_ALERTA,
    INDICE_DISPERSAO_DESFAVORAVEL,
    NOITE_FIM_H,
    NOITE_INICIO_H,
    VENTO_FRACO_KMH,
)

st.set_page_config(page_title="Risco de poluição em Candiota", page_icon="🏭", layout="wide")
alt.data_transformers.disable_max_rows()

ESTILO = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Atkinson+Hyperlegible:wght@400;700&display=swap');
html, body, .stApp, .stMarkdown, .stMarkdown p, .stMarkdown li, h1, h2, h3, label,
[data-testid="stCaptionContainer"], [data-testid="stMetricValue"],
[data-testid="stMetricLabel"], [data-testid="stSidebarNav"] a span {
  font-family: "Atkinson Hyperlegible", "Source Sans 3", system-ui, sans-serif;
}
h1 { font-size: 2.1rem !important; font-weight: 700 !important; letter-spacing: -0.01em; }
h2, h3 { font-weight: 700 !important; }
.eq { display: flex; flex-wrap: wrap; align-items: stretch; gap: .6rem;
      margin: .75rem 0 1.75rem; }
.eq-termo { flex: 1 1 15rem; background: #FFFFFF; border: 1px solid #D5DEE1;
            border-top: 5px solid; border-radius: 8px; padding: .9rem 1.1rem 1rem; }
.eq-resultado { flex: 1.25 1 17rem; border-radius: 8px; padding: .9rem 1.2rem 1rem;
                color: #FFFFFF; }
.eq-rotulo { font-size: .95rem; color: #51626A; }
.eq-valor { font-size: 1.35rem; font-weight: 700; line-height: 1.25; margin: .2rem 0 .45rem; }
.eq-nota { font-size: .98rem; line-height: 1.45; color: #3B4A50; max-width: 34rem; }
.eq-resultado .eq-rotulo, .eq-resultado .eq-nota { color: rgba(255, 255, 255, .92); }
.eq-resultado .eq-valor { font-size: 1.9rem; }
.eq-op { align-self: center; font-size: 2rem; color: #8A949A; padding: 0 .1rem; }
.marca { display: inline-block; width: .75rem; height: .75rem; border-radius: 50%;
         margin-right: .45rem; vertical-align: -.05rem; }
@media (max-width: 760px) {
  .eq-op { display: none; }
  .eq-resultado .eq-valor { font-size: 1.6rem; }
}
</style>
"""
st.markdown(ESTILO, unsafe_allow_html=True)

ROTULO_NIVEL = {NIVEL_CRITICO: "Período crítico", NIVEL_ALERTA: "Alerta de início (modelo)"}
ROTULO_EXPOSICAO = {"alta": "Alto", "moderada": "Moderado", "baixa": "Baixo"}
FMT_DATA = "%d/%m/%Y %Hh"


# ------------------------------------------------------------------- dados
def _versao(*caminhos) -> tuple:
    """Data de modificação dos arquivos: refaz o cache quando o pipeline roda de novo."""
    return tuple(p.stat().st_mtime if p.exists() else 0.0 for p in caminhos)


# O argumento `versao` (sem "_" na frente) entra na chave do cache: mudou o arquivo,
# o Streamlit recalcula sozinho.
@st.cache_resource(show_spinner="Abrindo o modelo...")
def modelo(versao: tuple) -> tuple[dict, str]:
    sha = hashlib.sha256(ARQ_MODELO.read_bytes()).hexdigest()[:16]
    return carregar_modelo(), sha


@st.cache_data(show_spinner="Calculando as previsões...")
def dados(versao: tuple) -> tuple[pd.DataFrame, dict, dict, list[str]]:
    pacote, _ = modelo(_versao(ARQ_MODELO))
    dataset, recentes = carregar_horas()
    linha = montar_linha_do_tempo(pacote, dataset, recentes)
    metadados, historico = carregar_metadados(), carregar_historico()
    problemas = conferir_com_metadados(linha, pacote, metadados, historico)
    return linha, metadados, historico, problemas


try:
    conferir_arquivos()
    PACOTE, SHA = modelo(_versao(ARQ_MODELO))
    DF, META, HIST, PROBLEMAS = dados(_versao(ARQ_MODELO, ARQ_METADADOS, ARQ_DATASET, ARQ_RECENTES))
except ArquivosFaltando as erro:
    st.error(
        "Faltam arquivos do pipeline:\n\n"
        + "\n".join(f"- `{p}`" for p in erro.faltando)
        + "\n\nNa raiz do repositório, rode `uv run python features.py` e "
        "`uv run python train.py` (ver APP.md) e recarregue a página."
    )
    st.stop()
except ValueError as erro:
    st.error(f"O modelo ou os dados não servem para este app: {erro}")
    st.stop()

LIMIAR = float(PACOTE["limiar_mw"])
LIMIAR_AVISO = float(PACOTE["limiar_aviso"])
H = int(PACOTE["horizonte_h"])
LAT = int(PACOTE["latencia_dados_ons_h"])
T_MIN, T_MAX = DF["din_instante"].min(), DF["din_instante"].max()
# Última hora em que já se sabe o que aconteceu de fato (o ONS publica com atraso)
T_REAL_MAX = DF.loc[DF["estado_real"].notna(), "din_instante"].max()


# ----------------------------------------------------- hora escolhida (replay)
def _hora_valida(t: pd.Timestamp, para_frente: bool) -> pd.Timestamp:
    """Há lacunas na grade: procura a hora existente mais próxima na direção pedida."""
    tempos = DF["din_instante"]
    candidatas = tempos[tempos >= t] if para_frente else tempos[tempos <= t]
    if candidatas.empty:
        return T_MAX if para_frente else T_MIN
    return candidatas.min() if para_frente else candidatas.max()


def definir_t(t: pd.Timestamp, para_frente: bool = True) -> None:
    t = _hora_valida(pd.Timestamp(t), para_frente)
    st.session_state.t = t
    st.session_state.data_sel = t.date()
    st.session_state.hora_sel = t.hour


def _ao_mudar_data_hora() -> None:
    escolhido = datetime.combine(st.session_state.data_sel, time(st.session_state.hora_sel))
    definir_t(pd.Timestamp(escolhido))


def _deslocar(horas: int) -> None:
    definir_t(st.session_state.t + pd.Timedelta(hours=horas), para_frente=horas > 0)


def _proximo_aviso() -> None:
    t = st.session_state.t
    alertas = DF.loc[DF["alerta"], "din_instante"]
    inicios = alertas[
        alertas.diff().fillna(pd.Timedelta(days=999)) > pd.Timedelta(hours=AGRUPAR_AVISOS_H)
    ]
    seguintes = inicios[inicios > t]
    if not seguintes.empty:
        definir_t(seguintes.min())


if "t" not in st.session_state:
    primeiro = DF.loc[DF["alerta"] & ~DF["recente"], "din_instante"]
    definir_t(primeiro.min() if not primeiro.empty else T_MIN)


def barra_lateral() -> None:
    with st.sidebar:
        st.markdown("### Momento simulado")
        st.date_input(
            "Data",
            min_value=T_MIN.date(),
            max_value=T_MAX.date(),
            key="data_sel",
            on_change=_ao_mudar_data_hora,
            format="DD/MM/YYYY",
        )
        st.selectbox(
            "Hora",
            list(range(24)),
            key="hora_sel",
            on_change=_ao_mudar_data_hora,
            format_func=lambda h: f"{h:02d}h",
        )
        c1, c2, c3, c4 = st.columns(4)
        c1.button("−24h", on_click=_deslocar, args=(-24,), width="stretch")
        c2.button("−1h", on_click=_deslocar, args=(-1,), width="stretch")
        c3.button("+1h", on_click=_deslocar, args=(1,), width="stretch")
        c4.button("+24h", on_click=_deslocar, args=(24,), width="stretch")
        st.button("Próximo aviso ▶", on_click=_proximo_aviso, width="stretch")
        st.caption(
            f"Simulação: de {T_MIN:%d/%m/%Y} a {T_MAX:%d/%m/%Y} (período de teste, que o modelo "
            "nunca viu no treino, e horas recentes). Cada hora mostra só o que se sabia nela."
        )


def aviso_conferencia() -> None:
    if PROBLEMAS:
        st.warning(
            "O modelo e os dados não batem com o que o train.py reportou ("
            + "; ".join(PROBLEMAS)
            + "). Rode `features.py` e `train.py` de novo. Veja o APP.md."
        )


# ----------------------------------------------------------------- gráficos
def grafico_serie(
    janela: pd.DataFrame,
    agora: pd.Timestamp | None = None,
    mostrar_inicios: bool = False,
    altura: int = 300,
    ultimo_ons: pd.Timestamp | None = None,
) -> alt.LayerChart:
    x = alt.X("din_instante:T", title=None, axis=alt.Axis(format="%d/%m %Hh"))

    faixas = janela.loc[janela["nivel"].isin(ROTULO_NIVEL), ["din_instante", "nivel"]].copy()
    faixas["fim"] = faixas["din_instante"] + pd.Timedelta(hours=1)
    faixas["nivel"] = faixas["nivel"].map(ROTULO_NIVEL)
    camadas = [
        alt.Chart(faixas)
        .mark_rect(opacity=0.22)
        .encode(
            x="din_instante:T",
            x2="fim:T",
            color=alt.Color(
                "nivel:N",
                title="Nível",
                scale=alt.Scale(
                    domain=list(ROTULO_NIVEL.values()),
                    range=[NIVEIS[k].cor for k in ROTULO_NIVEL],
                ),
            ),
        )
    ]

    linhas = janela.melt(
        id_vars="din_instante",
        value_vars=["geracao_mw", "media_24h_mw"],
        var_name="serie",
        value_name="mw",
    )
    linhas["serie"] = linhas["serie"].map(
        {"geracao_mw": "Geração horária", "media_24h_mw": "Média de 24h"}
    )
    camadas.append(
        alt.Chart(linhas)
        .mark_line()
        .encode(
            x=x,
            y=alt.Y("mw:Q", title="Geração Candiota (MWmed)"),
            color=alt.Color(
                "serie:N",
                title="Série",
                scale=alt.Scale(
                    domain=["Geração horária", "Média de 24h"], range=["#B0B7C3", "#1F3A93"]
                ),
            ),
            strokeWidth=alt.condition(
                alt.datum.serie == "Média de 24h", alt.value(2.5), alt.value(1)
            ),
            tooltip=[
                alt.Tooltip("din_instante:T", title="Hora", format=FMT_DATA),
                "serie:N",
                alt.Tooltip("mw:Q", title="MWmed", format=".0f"),
            ],
        )
    )
    camadas.append(
        alt.Chart(pd.DataFrame({"limiar": [LIMIAR]}))
        .mark_rule(color=NIVEIS[NIVEL_CRITICO].cor, strokeDash=[6, 4])
        .encode(y="limiar:Q", tooltip=[alt.Tooltip("limiar:Q", title="Limiar (MWmed)")])
    )
    if mostrar_inicios:
        inicios = janela[janela["inicio_real"]]
        camadas.append(
            alt.Chart(inicios)
            .mark_rule(color="#7B241C", strokeWidth=2)
            .encode(
                x="din_instante:T",
                tooltip=[alt.Tooltip("din_instante:T", title="Início real", format=FMT_DATA)],
            )
        )
    if ultimo_ons is not None:
        marca_ons = pd.DataFrame({"din_instante": [ultimo_ons], "rotulo": ["último dado do ONS"]})
        camadas.append(
            alt.Chart(marca_ons)
            .mark_rule(color="#7F8C8D", strokeDash=[2, 3], strokeWidth=2)
            .encode(
                x="din_instante:T",
                tooltip=["rotulo:N", alt.Tooltip("din_instante:T", title="Hora", format=FMT_DATA)],
            )
        )
    if agora is not None:
        marca = pd.DataFrame({"din_instante": [agora]})
        camadas.append(
            alt.Chart(marca).mark_rule(color="black", strokeWidth=2).encode(x="din_instante:T")
        )
    return (
        alt.layer(*camadas)
        .resolve_scale(color="independent")
        .properties(height=altura)
        .interactive(bind_y=False)
    )


def grafico_exposicao(janela: pd.DataFrame, agora: pd.Timestamp | None = None) -> alt.LayerChart:
    """Faixa colorida com o risco de concentração (e a dispersão prevista) de cada hora."""
    dados_ = janela[["din_instante", "exposicao", "dispersao"]].copy()
    dados_["fim"] = dados_["din_instante"] + pd.Timedelta(hours=1)
    dados_["Risco"] = dados_["exposicao"].map(ROTULO_EXPOSICAO)
    dados_["Dispersão prevista"] = dados_["dispersao"].map(rotulo_dispersao)
    camadas = [
        alt.Chart(dados_)
        .mark_rect()
        .encode(
            x=alt.X("din_instante:T", title=None, axis=None),
            x2="fim:T",
            # Altura fixa da faixa: no Streamlit a altura do gráfico inclui legenda e eixo, e
            # sem isso a faixa some (fica com altura zero)
            y=alt.value(0),
            y2=alt.value(26),
            color=alt.Color(
                "Risco:N",
                title="Risco de concentração",
                legend=alt.Legend(orient="top", direction="horizontal", titleLimit=220),
                scale=alt.Scale(
                    domain=[ROTULO_EXPOSICAO[k] for k in NIVEIS_EXPOSICAO],
                    range=[n.cor for n in NIVEIS_EXPOSICAO.values()],
                ),
            ),
            tooltip=[
                alt.Tooltip("din_instante:T", title="Hora", format=FMT_DATA),
                "Risco:N",
                "Dispersão prevista:N",
            ],
        )
    ]
    if agora is not None:
        camadas.append(
            alt.Chart(pd.DataFrame({"din_instante": [agora]}))
            .mark_rule(color="black", strokeWidth=2)
            .encode(x="din_instante:T", y=alt.value(0), y2=alt.value(26))
        )
    return alt.layer(*camadas).properties(height=80)


def grafico_probabilidade(
    janela: pd.DataFrame, agora: pd.Timestamp | None = None
) -> alt.LayerChart:
    """Probabilidade calibrada hora a hora, com as faixas e o limiar de aviso."""
    x = alt.X("din_instante:T", title=None, axis=alt.Axis(format="%d/%m %Hh"))
    cortes = list(PACOTE["faixas"])
    fundos = pd.DataFrame(
        {
            "de": [f["prob_minima"] for f in cortes],
            "ate": [f["prob_minima"] for f in cortes[1:]] + [1.0],
            "faixa": [rotulo_faixa(f["faixa"]) for f in cortes],
        }
    )
    camadas = [
        alt.Chart(fundos)
        .mark_rect(opacity=0.10)
        .encode(
            y=alt.Y("de:Q", scale=alt.Scale(domain=[0, 1])),
            y2="ate:Q",
            color=alt.Color(
                "faixa:N",
                title="Faixa",
                scale=alt.Scale(
                    domain=[rotulo_faixa(f["faixa"]) for f in cortes],
                    range=[cor_faixa(f["faixa"]) for f in cortes],
                ),
            ),
        ),
        alt.Chart(janela)
        .mark_line(color="#1F3A93", point=False)
        .encode(
            x=x,
            y=alt.Y("prob:Q", title="Probabilidade de início", axis=alt.Axis(format="%")),
            tooltip=[
                alt.Tooltip("din_instante:T", title="Hora", format=FMT_DATA),
                alt.Tooltip("prob:Q", title="Probabilidade", format=".0%"),
                alt.Tooltip("faixa:N", title="Faixa"),
            ],
        ),
        alt.Chart(pd.DataFrame({"limiar": [LIMIAR_AVISO]}))
        .mark_rule(color=NIVEIS[NIVEL_ALERTA].cor, strokeDash=[6, 4])
        .encode(
            y="limiar:Q", tooltip=[alt.Tooltip("limiar:Q", title="Limiar de aviso", format=".0%")]
        ),
    ]
    if agora is not None:
        camadas.append(
            alt.Chart(pd.DataFrame({"din_instante": [agora]}))
            .mark_rule(color="black", strokeWidth=2)
            .encode(x="din_instante:T")
        )
    return alt.layer(*camadas).properties(height=170).interactive(bind_y=False)


def _termo(termo: dict[str, str], classe: str = "eq-termo") -> str:
    estilo = (
        f"background:{termo['cor']}"
        if classe == "eq-resultado"
        else (f"border-top-color:{termo['cor']}")
    )
    return (
        f'<div class="{classe}" style="{estilo}">'
        f'<div class="eq-rotulo">{termo["rotulo"]}</div>'
        f'<div class="eq-valor">{termo["valor"]}</div>'
        f'<div class="eq-nota">{termo["nota"]}</div></div>'
    )


def equacao(linha: pd.Series) -> None:
    """Cartão principal: usinas × atmosfera = risco de concentração de poluentes."""
    termos = termos_equacao(linha, LIMIAR)
    st.markdown(
        f"""<div class="eq" role="group" aria-label="Como o risco é calculado">
        {_termo(termos["usinas"])}<div class="eq-op" aria-hidden="true">×</div>
        {_termo(termos["atmosfera"])}<div class="eq-op" aria-hidden="true">=</div>
        {_termo(termos["risco"], "eq-resultado")}</div>""",
        unsafe_allow_html=True,
    )


def confianca(nivel, linha: pd.Series) -> None:
    """Quanto confiar no modelo de despacho: faixa e acerto medido no teste."""
    st.subheader("Confiança do modelo")
    if nivel.codigo == NIVEL_CRITICO or not linha["faixa"]:
        st.markdown(
            "O período crítico já está em curso pelo último dado do ONS. O índice de "
            "confiança só vale para horas sem período crítico."
        )
        return
    st.markdown(
        f'<span class="marca" style="background:{cor_faixa(linha["faixa"])}"></span>'
        f"Faixa **{rotulo_faixa(linha['faixa']).lower()}** "
        f"(chance de início de {linha['prob']:.0%}; aviso a partir de {LIMIAR_AVISO:.0%}).",
        unsafe_allow_html=True,
    )
    st.markdown(texto_acerto_faixa(PACOTE, linha["faixa"]))


# -------------------------------------------------------------------- páginas
def painel(t: pd.Timestamp, atual: bool) -> None:
    linha = DF.loc[DF["din_instante"] == t].iloc[0]
    nivel = nivel_da_hora(linha)
    ate = t + pd.Timedelta(hours=H)
    ons = t - pd.Timedelta(hours=LAT)

    if atual:
        st.title(f"Candiota, próximas {H}h")
        st.caption(
            f"Previsão feita em {t:%d/%m às %Hh}, válida até {ate:%d/%m às %Hh}. Geração do ONS "
            f"até {ons:%d/%m %Hh} (a publicação aberta atrasa {LAT}h); previsão do tempo já "
            "publicada até essa hora."
        )
        atraso_h = (pd.Timestamp.now().floor("h") - t).total_seconds() / 3600
        if atraso_h > 24:
            st.warning(
                f"Os dados mais recentes são de {atraso_h / 24:.1f} dias atrás, então boa parte "
                f"da janela desta previsão (até {ate:%d/%m às %Hh}) já passou. Rode a coleta, o "
                f"features.py e o train.py de novo (ver APP.md). Limite das fontes: geração "
                f"ONS até {HIST.get('fim_geracao_ons') or '?'}, "
                f"clima até {HIST.get('fim_clima') or '?'}."
            )
    else:
        st.title(f"Candiota em {t:%d/%m/%Y às %Hh}")
        st.caption(
            "Simulação: a tela mostra só o que se sabia nessa hora. Use a barra lateral para "
            "mudar o momento."
        )
    aviso_conferencia()
    usa_previsao = any(f.startswith("prev_") for f in PACOTE["features"])
    if usa_previsao and not linha["previsao_tempo"] and nivel.codigo != NIVEL_CRITICO:
        st.warning(
            "A previsão do tempo para esta hora não está nos dados: o modelo está prevendo sem "
            "ela. Trate o índice com mais cautela."
        )
    equacao(linha)

    esquerda, direita = st.columns([1, 2], gap="large")
    with esquerda:
        st.subheader("O que fazer")
        st.markdown("\n".join(f"- {acao}" for acao in acoes_exposicao(linha)))
        inicio_aviso = inicio_do_aviso_ativo(DF, t)
        if inicio_aviso is not None:
            horas = int((t - inicio_aviso).total_seconds() // 3600)
            st.info(f"Alerta de início ativo desde {inicio_aviso:{FMT_DATA}} (há {horas}h).")
        elif nivel.codigo != NIVEL_CRITICO and (ult := ultimo_alerta_ate(DF, t)) is not None:
            horas = int((t - ult).total_seconds() // 3600)
            if horas <= H:
                st.info(f"Último alerta de início emitido há {horas}h ({ult:{FMT_DATA}}).")
        st.caption(
            "Sugestões gerais; o protocolo de cada unidade é definido pela coordenação de "
            "saúde. O sistema estima a possibilidade de concentração de poluentes, sem "
            "medir a poluição nem prever casos clínicos."
        )
        confianca(nivel, linha)

    with direita:
        st.subheader("Últimos 7 dias")
        revelar = False
        if not atual and t < T_REAL_MAX:
            revelar = st.toggle(
                f"Mostrar o que aconteceu nas {H}h seguintes (só para avaliação)", value=False
            )
        fim = t + pd.Timedelta(hours=H) if revelar else t
        janela = DF[(DF["din_instante"] > t - pd.Timedelta(days=7)) & (DF["din_instante"] <= fim)]
        st.altair_chart(grafico_exposicao(janela, agora=t), width="stretch")
        st.altair_chart(
            grafico_serie(janela, agora=t, mostrar_inicios=revelar, ultimo_ons=ons),
            width="stretch",
        )
        st.altair_chart(grafico_probabilidade(janela, agora=t), width="stretch")
        st.caption(
            "No topo, o risco de concentração em cada hora. No meio, a geração real (até o "
            "último dado do ONS, em tracejado cinza) e o nível do despacho; a linha preta é "
            "agora. Embaixo, a chance de início do período crítico, com as faixas de confiança "
            "e o limiar de aviso."
        )
        if revelar:
            futuros = DF[
                (DF["din_instante"] > t)
                & (DF["din_instante"] <= t + pd.Timedelta(hours=H))
                & DF["inicio_real"]
            ]
            if futuros.empty:
                st.caption(f"Nenhum período crítico começou nas {H}h seguintes.")
            else:
                h = int((futuros["din_instante"].min() - t).total_seconds() // 3600)
                st.caption(f"Um período crítico começou {h}h depois (linha vermelho-escura).")


def pagina_previsao_atual() -> None:
    painel(T_MAX, atual=True)


def pagina_simulacao() -> None:
    barra_lateral()
    painel(st.session_state.t, atual=False)


def pagina_linha_do_tempo() -> None:
    st.title("Linha do tempo dos avisos")
    st.caption(
        "Período de teste e horas recentes, com os inícios reais dos períodos críticos. "
        "Serve para avaliar os avisos: aqui o futuro aparece. Avisos cuja janela ainda não "
        "terminou ficam em aberto."
    )
    aviso_conferencia()
    padrao_ini = max(T_MIN.date(), (T_MAX - pd.Timedelta(days=90)).date())
    intervalo = st.date_input(
        "Período",
        value=(padrao_ini, T_MAX.date()),
        min_value=T_MIN.date(),
        max_value=T_MAX.date(),
        format="DD/MM/YYYY",
    )
    if not isinstance(intervalo, tuple) or len(intervalo) != 2:
        st.info("Escolha a data inicial e a final.")
        return
    ini = pd.Timestamp(intervalo[0])
    fim = pd.Timestamp(intervalo[1]) + timedelta(days=1)
    janela = DF[(DF["din_instante"] >= ini) & (DF["din_instante"] < fim)]
    st.altair_chart(grafico_exposicao(janela), width="stretch")
    st.altair_chart(grafico_serie(janela, mostrar_inicios=True, altura=340), width="stretch")
    st.altair_chart(grafico_probabilidade(janela), width="stretch")
    risco = janela["exposicao"].value_counts(normalize=True)
    st.caption(
        "Risco de concentração no período: "
        + ", ".join(
            f"{ROTULO_EXPOSICAO[k].lower()} {risco.get(k, 0):.0%} das horas"
            for k in NIVEIS_EXPOSICAO
        )
        + "."
    )

    eventos = pd.DatetimeIndex(DF.loc[DF["inicio_real"], "din_instante"])
    # Confirmado = a geração real esteve em período crítico durante o aviso ou até H horas
    # depois (com o atraso do ONS, o período pode ter começado antes do aviso ser emitido)
    horas_criticas = pd.DatetimeIndex(DF.loc[DF["estado_real"] == 1, "din_instante"])
    ep = episodios_de_aviso(DF.loc[DF["alerta"], "din_instante"], horas_criticas, H)
    ep = ep[(ep["inicio"] >= ini) & (ep["inicio"] < fim)]
    eventos_janela = eventos[(eventos >= ini) & (eventos < fim)]

    # Aviso cuja janela de confirmação passa do fim dos dados: ainda não dá para julgar
    aberto = ~ep["confirmado"].astype(bool) & (
        ep["ultimo_alerta"] + pd.Timedelta(hours=H) > T_REAL_MAX
    )
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Avisos emitidos", len(ep))
    m2.metric("Confirmados", int(ep["confirmado"].sum()))
    m3.metric("Falsos", int((~ep["confirmado"].astype(bool) & ~aberto).sum()))
    m4.metric("Inícios reais no período", len(eventos_janela))

    if not ep.empty:
        alertas = DF.loc[DF["alerta"], ["din_instante", "prob", "dispersao"]]
        prob_max = [
            alertas.loc[alertas["din_instante"].between(a, b), "prob"].max()
            for a, b in zip(ep["inicio"], ep["ultimo_alerta"], strict=True)
        ]
        disp_aviso = [
            rotulo_dispersao(
                "desfavoravel"
                if (
                    alertas.loc[alertas["din_instante"].between(a, b), "dispersao"]
                    == "desfavoravel"
                ).any()
                else alertas.loc[alertas["din_instante"] == a, "dispersao"].iloc[0]
            )
            for a, b in zip(ep["inicio"], ep["ultimo_alerta"], strict=True)
        ]
        tabela = pd.DataFrame(
            {
                "Início do aviso": ep["inicio"].dt.strftime(FMT_DATA),
                "Último alerta": ep["ultimo_alerta"].dt.strftime(FMT_DATA),
                "Probabilidade máxima": [f"{p:.0%}" for p in prob_max],
                "Dispersão prevista": disp_aviso,
                "Confirmado": np.select(
                    [ep["confirmado"].astype(bool), aberto],
                    ["✅ sim", "⏳ em aberto"],
                    default="❌ não",
                ),
                "Período crítico a partir de": ep["inicio_real"].dt.strftime(FMT_DATA).fillna("—"),
                "Antecedência (h)": ep["antecedencia_h"].round(0),
            }
        )
        st.dataframe(tabela, hide_index=True, width="stretch")
    st.caption(
        f"Alertas a menos de {AGRUPAR_AVISOS_H}h um do outro contam como um aviso. Confirmado = "
        f"a geração real esteve em período crítico durante o aviso ou até {H}h depois do último "
        "alerta. Os números oficiais do teste (página Sobre o modelo) vêm do train.py, que é "
        "mais rígido: só confirma o aviso se o período crítico COMEÇOU (pelo dado real, sem o "
        f"atraso de {LAT}h) depois do início do aviso. Por isso podem ser um pouco menores que "
        "estes. Dispersão prevista: desfavorável se alguma hora do aviso teve previsão "
        "desfavorável."
    )


def nome_modelo(nome: str) -> str:
    """random_forest__completo -> Random Forest (janela completa)."""
    modelo_, _, janela = nome.partition("__")
    rotulos = {
        "logistica_enxuta": "Regressão logística enxuta (5 variáveis)",
        "random_forest": "Random Forest",
        "random_forest_enxuto": "Random Forest enxuto (8 variáveis)",
        "regressao_logistica": "Regressão logística",
        "proximidade": "Modelo de uma variável (média de 24h calibrada)",
    }
    janelas = {"completo": "janela completa", "ponderado": "janela ponderada"}
    texto = rotulos.get(modelo_, modelo_.replace("_", " "))
    return f"{texto} ({janelas.get(janela, janela)})" if janela else texto


def _fmt_avisos(m: dict) -> str:
    conf, emit = m.get("avisos_confirmados", 0), m.get("avisos_emitidos", 0)
    return f"{conf}/{emit} ({conf / emit:.0%})" if emit else "—"


def _fmt_ic(par, fmt: str) -> str:
    """[a, b] -> 'a a b' (vazio se o intervalo não existir)."""
    if not par or any(pd.isna(v) for v in par):
        return "—"
    return f"{fmt.format(par[0])} a {fmt.format(par[1])}"


def secao_dispersao() -> None:
    """Camada de dispersão: regra, quanto a previsão concorda com o observado e limites."""
    st.subheader("Camada de dispersão (previsão do tempo)")
    regra_hora = (
        "as três condições juntas"
        if INDICE_DISPERSAO_DESFAVORAVEL >= 3
        else f"pelo menos {INDICE_DISPERSAO_DESFAVORAVEL} das três condições"
    )
    st.markdown(
        f"""
A mesma geração de Candiota pode ou não virar poluição perto do solo: depende de a atmosfera
dispersar. Cada hora das próximas {H}h recebe um índice de 0 a 3, calculado com a **previsão
do tempo já emitida** para Candiota (a mesma regra do índice com o clima observado):

- **vento a 10 m previsto abaixo de {VENTO_FRACO_KMH:.0f} km/h** (pouca mistura do ar);
- **amplitude térmica prevista acima de {AMPLITUDE_ALTA_C:.0f} °C em 24h** (céu limpo, o solo
  esfria rápido à noite);
- **noite** ({NOITE_INICIO_H}h às {NOITE_FIM_H:02d}h).

Hora desfavorável: {regra_hora} (a assinatura da inversão térmica radiativa). **Dispersão
desfavorável** quando há pelo menos **{HORAS_DESFAVORAVEIS_ALERTA} horas desfavoráveis** nas
próximas 24h ou entre 24h e 48h. A previsão usada em cada hora foi publicada pelo menos 24h
antes (mesmo teste anti-vazamento dos outros atributos de previsão).

**Risco de concentração** = despacho × dispersão: **alto** com período crítico (ou alerta de
início) e dispersão desfavorável; **moderado** com período crítico (ou alerta) e dispersão
favorável ou sem previsão; **baixo** sem período crítico nem alerta.
"""
    )
    conc = HIST.get("dispersao_prevista_vs_observada", {})
    disp = HIST.get("dispersao_prevista", {})
    if conc.get("disponivel"):
        st.markdown(
            f"**Previsão × clima observado** ({conc['horas_comparadas']} horas, rodada de "
            f"{conc['rodada_dias_antes']} dias antes): a previsão marcou a hora desfavorável "
            f"igual ao observado em **{conc['concordancia_pct']:.0f}%** das horas. Das horas "
            f"desfavoráveis observadas, a previsão pegou **{conc['sensibilidade_pct']:.0f}%**; "
            f"das horas que a previsão marcou, **{conc['precisao_pct']:.0f}%** foram "
            "desfavoráveis de fato."
        )
    if disp.get("disponivel") and disp.get("pct_desfavoravel") is not None:
        st.caption(
            f"No dataset, a dispersão prevista foi desfavorável em {disp['pct_desfavoravel']:.0f}% "
            "das horas com previsão"
            + (
                f" ({disp['pct_desfavoravel_em_periodo_critico']:.0f}% nas horas de período "
                "crítico)."
                if disp.get("pct_desfavoravel_em_periodo_critico") is not None
                else "."
            )
        )
    if not conc.get("disponivel"):
        st.info(
            "Sem previsão de vento a 10 m nos dados: rode `ingest_previsao.py` e `features.py` "
            "de novo para ativar a camada de dispersão."
        )


def pagina_modelo() -> None:
    st.title("Sobre o modelo")
    aviso_conferencia()
    calibracao = {"isotonica": "isotônica", "sigmoide": "sigmoide"}.get(
        PACOTE.get("calibracao", "isotonica"), PACOTE.get("calibracao")
    )
    st.markdown(
        f"""
**Objetivo:** avisar a UBS sobre a **possibilidade de concentração de poluentes** perto do
solo nas próximas **{H}h**. O sistema junta duas camadas: (1) as usinas a carvão de Candiota
vão estar emitindo muito? (modelo de despacho) e (2) a atmosfera vai dispersar a poluição?
(previsão do tempo). Ele não mede poluição nem prevê casos clínicos.

**Período crítico (despacho):** média da geração das usinas a carvão de Candiota (Candiota III
e Pampa Sul, ~94% da geração fóssil do RS) nas últimas 24h acima de **{LIMIAR:.0f} MWmed**
(percentil 75 do treino), usada como indicador operacional de emissões.

**Pergunta do modelo de despacho:** está calmo agora; o período crítico vai começar nas
próximas **{H}h**? Os dados do ONS chegam com **{LAT}h de atraso**; clima observado, previsão
do tempo e calendário não atrasam.

**Modelo:** {nome_modelo(PACOTE["nome"])} com calibração {calibracao} (escolhida pela
validação), treinado com dados até
{pd.Timestamp(PACOTE["treinado_ate"]):%d/%m/%Y}. Aviso quando a probabilidade calibrada passa
de **{LIMIAR_AVISO:.0%}** (limiar fixado no config.py ou escolhido por F1 só com o treino).
"""
    )

    secao_dispersao()

    st.subheader("Índice de confiança (despacho)")
    faixas = pd.DataFrame(PACOTE["faixas"])
    faixas["ate"] = [*faixas["prob_minima"].iloc[1:], 1.0]
    st.dataframe(
        pd.DataFrame(
            {
                "Faixa": faixas["faixa"].map(rotulo_faixa),
                "Probabilidade": [
                    f"{a:.0%} a {b:.0%}"
                    for a, b in zip(faixas["prob_minima"], faixas["ate"], strict=True)
                ],
                "Acerto no teste": faixas["acerto_teste_pct"].map(
                    lambda v: "—" if pd.isna(v) else f"{v:.0%}"
                ),
                "Horas no teste": faixas["horas_teste"],
            }
        ),
        hide_index=True,
        width="content",
    )
    st.caption(
        f"Acerto = % das horas da faixa em que o período crítico começou de fato em até {H}h. "
        "Os cortes foram fixados antes de ver o teste. É esse número, e não a probabilidade "
        "bruta, que a UBS deve usar para calibrar a reação."
    )

    st.subheader("Resultado no teste (dados nunca vistos no treino)")
    m = META["teste"]
    r = META.get("comparacao_teste", META.get("proximidade_teste"))
    comp = nome_modelo(META.get("comparacao_nome", "proximidade"))
    if PACOTE["nome"].startswith("random_forest_enxuto"):
        st.info(
            "O produto é um Random Forest com 8 variáveis. Ele teve o menor erro (Brier) na "
            "validação, mas mais avisos falsos que o modelo de uma variável (2,4 contra 1,8 por "
            "mês). A equipe o escolheu pelo requisito de aprendizado de máquina do desafio. A "
            f"comparação abaixo é com: {comp}."
        )
    if PACOTE["nome"] == "proximidade":
        st.info(
            "O produto é o modelo de uma variável (média de 24h calibrada). Um Random Forest "
            "enxuto teve erro um pouco menor na validação, mas deu mais avisos falsos, e por "
            "isso não foi adotado. A comparação abaixo é com o melhor dos outros modelos na "
            f"validação: {comp}."
        )
    linhas = [
        ("Brier (menor = melhor)", "brier", "{:.3f}"),
        ("Brier skill (> 0 = melhor que a taxa média)", "brier_skill", "{:+.2f}"),
        ("PR-AUC", "pr_auc", "{:.2f}"),
        ("Avisos falsos por mês", "avisos_falsos_por_mes", "{:.1f}"),
        ("Antecedência mediana (h)", "antecedencia_mediana_h", "{:.0f}"),
    ]
    tabela = pd.DataFrame(
        {
            "Métrica": ["Avisos confirmados", *(rot for rot, _, _ in linhas)],
            "Modelo (produto)": [
                _fmt_avisos(m),
                *(fmt.format(m[c]) if pd.notna(m.get(c)) else "—" for _, c, fmt in linhas),
            ],
            f"Comparação: {comp}": [
                _fmt_avisos(r),
                *(fmt.format(r[c]) if pd.notna(r.get(c)) else "—" for _, c, fmt in linhas),
            ],
        }
    )
    st.dataframe(tabela, hide_index=True, width="stretch")
    st.caption(
        f"{m.get('eventos', '?')} inícios de período crítico no teste: trate as porcentagens como "
        "aproximadas. A calibração é escolhida só com dados de treino. O modelo e o limiar de "
        "aviso foram fixados em 15/12, depois de o teste já ter sido visto: a avaliação limpa é "
        "a auditoria diária."
    )
    ic = META.get("intervalos_teste")
    if ic:
        nivel = f"{ic['nivel']:.0%}"
        st.markdown(
            f"**Intervalos de {nivel}** (teste reamostrado em semanas):\n"
            f"- Brier: produto {_fmt_ic(ic['brier_produto'], '{:.3f}')}, comparação "
            f"{_fmt_ic(ic['brier_regra'], '{:.3f}')}. O produto teve Brier menor em "
            f"**{ic['prob_produto_melhor_que_regra']:.0%}** dos sorteios.\n"
            f"- Avisos confirmados: produto {_fmt_ic(m.get('avisos_confirmados_ic'), '{:.0%}')}, "
            f"comparação {_fmt_ic(r.get('avisos_confirmados_ic'), '{:.0%}')}.\n"
            + "".join(
                f"- Acerto da faixa {rotulo_faixa(f['faixa'])}: "
                f"{_fmt_ic(ic.get('acerto_' + f['faixa']), '{:.0%}')}\n"
                for f in PACOTE["faixas"]
            )
        )
        st.caption(
            "Intervalos largos ou que se cruzam = a diferença pode ser acaso, por causa dos "
            "poucos episódios no teste."
        )

    criterios = [
        (
            "Brier skill > 0 e Brier menor que o da comparação",
            m["brier_skill"] > 0 and m["brier"] < r["brier"],
            f"skill {m['brier_skill']:+.2f}; Brier {m['brier']:.3f} vs. {r['brier']:.3f}",
        ),
        (
            "Avisos falsos por mês no máximo iguais aos da comparação",
            m["avisos_falsos_por_mes"] <= r["avisos_falsos_por_mes"] + 1e-9,
            f"{m['avisos_falsos_por_mes']:.1f} vs. {r['avisos_falsos_por_mes']:.1f}",
        ),
    ]
    alta = faixas.loc[faixas["faixa"] == "alta", "acerto_teste_pct"]
    baixa = faixas.loc[faixas["faixa"] == "baixa", "acerto_teste_pct"]
    with st.expander("Critérios combinados antes do teste para dizer que o ML vale a pena"):
        for texto, ok, detalhe in criterios:
            st.markdown(f"- {'✅' if ok else '❌'} {texto}: {detalhe}")
        if len(alta) and len(baixa):
            st.markdown(
                f"- Faixas bem separadas: ALTA acertou {alta.iloc[0]:.0%} e BAIXA "
                f"{baixa.iloc[0]:.0%} (julgamento da equipe)"
            )

    grafico = DIR_ARTEFATOS / "confiabilidade_teste.png"
    comparativo = DIR_ARTEFATOS / "comparativo.csv"
    if grafico.exists() or comparativo.exists():
        with st.expander("Curva de confiabilidade e alternativas comparadas"):
            if grafico.exists():
                st.image(str(grafico), width=420)
                st.caption("Pontos perto da diagonal = probabilidade bem calibrada.")
            if comparativo.exists():
                comp = pd.read_csv(comparativo)
                comp["combinacao"] = comp["combinacao"].map(nome_modelo)
                colunas = [
                    "combinacao",
                    "selecionado",
                    "cv_brier",
                    "teste_brier",
                    "teste_brier_skill",
                    "teste_avisos_confirmados",
                    "teste_avisos_emitidos",
                    "teste_avisos_falsos_por_mes",
                ]
                st.dataframe(comp[[c for c in colunas if c in comp]], hide_index=True)

    imp = importancias(PACOTE)
    if not imp.empty:
        st.subheader("O que mais pesa no alerta de despacho")
        imp["Variável"] = imp["atributo"].map(rotulo_atributo)
        linear = not hasattr(PACOTE["modelo"], "feature_importances_")
        if linear:
            st.caption(
                "Coeficientes da regressão logística com as variáveis padronizadas: positivo "
                "aumenta a chance de período crítico, negativo diminui."
            )
        st.altair_chart(
            alt.Chart(imp)
            .mark_bar(color="#1F3A93")
            .encode(
                x=alt.X("valor:Q", title="Coeficiente padronizado" if linear else "Importância"),
                y=alt.Y("Variável:N", sort="-x", title=None, axis=alt.Axis(labelLimit=360)),
                tooltip=["atributo", alt.Tooltip("valor:Q", format=".3f")],
            )
            .properties(height=28 * len(imp)),
            width="stretch",
        )

    st.subheader("Limitações")
    st.markdown(
        f"""
- **Concentração não é medida pelo sistema:** o risco combina geração e uma regra de
  dispersão. Na comparação com o SO₂ medido em uma estação de Candiota (435 dias, 2024–2025),
  os dias de risco alto tiveram SO₂ maior que os de risco baixo. O ganho da dispersão (alto
  contra moderado) apareceu no conjunto, mas não ficou claro só em 2025.
- **Dispersão é uma heurística:** vento fraco, amplitude térmica alta e noite indicam
  condições de inversão, mas não a comprovam (não há sondagem vertical da atmosfera).
- **Atraso do ONS:** o modelo só vê a geração até {LAT}h antes da hora da previsão. Um
  período crítico pode já ter começado sem aparecer nos dados abertos.
- **Previsão do tempo só a partir de 2024:** antes disso o modelo treina sem ela e a camada
  de dispersão fica sem previsão.
- **Poucos eventos no teste:** um ou dois inícios a mais mudam as porcentagens.
- **Mudança de regime:** a geração de Candiota passou a operar alta a partir do fim de 2024.
- **Só Candiota:** as usinas de Canoas (diesel) e Uruguaiana ficam desligadas quase o tempo
  todo e não entram no alerta. Para UBSs da região metropolitana, o alerta não se aplica.
- **Fim do período não é previsto:** desmobilizar quando a média de 24h volta abaixo do limiar.
- **Dados:** só bases públicas agregadas (ONS, Open-Meteo). Nenhum dado pessoal (LGPD).
"""
    )
    st.caption(f"Modelo `{ARQ_MODELO.name}` · {PACOTE['nome']} · sha {SHA}")


def pagina_auditoria() -> None:
    st.title("Auditoria das previsões")
    st.caption(
        "Cada vez que o registrar_previsao.py roda, a previsão atual é gravada em "
        "auditoria/previsoes.csv **antes** de o resultado existir. Quando o ONS publica o "
        "período previsto, a previsão é conferida aqui. Versione esse arquivo no Git: o "
        "horário do commit prova que a previsão veio antes do resultado."
    )
    if not AUDITORIA_PATH.exists():
        st.info("Nenhuma previsão registrada ainda. Rode `uv run python registrar_previsao.py`.")
        return
    reg = auditar_previsoes(pd.read_csv(AUDITORIA_PATH, dtype=str), DF)
    avaliadas = reg[reg["resultado"].isin(["acerto", "falso alarme", "não avisou"])]
    alertas = avaliadas[avaliadas["alerta"]]
    acertos = int((avaliadas["resultado"] == "acerto").sum())
    alertas_ok = int((alertas["resultado"] == "acerto").sum())

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Previsões registradas", len(reg))
    m2.metric("Já conferidas", len(avaliadas))
    m3.metric("Acertos", f"{acertos}/{len(avaliadas)}" if len(avaliadas) else "—")
    m4.metric("Alertas confirmados", f"{alertas_ok}/{len(alertas)}" if len(alertas) else "—")
    if (reg["resultado"] == "aguardando").any():
        st.caption(
            f"Dado real do ONS conhecido até {T_REAL_MAX:{FMT_DATA}}. Previsões cuja janela "
            "passa disso ficam aguardando: rode a coleta e o pipeline de novo depois."
        )

    if len(avaliadas):
        por_faixa = (
            avaliadas.groupby("faixa")["houve_periodo_critico"]
            .agg(previsoes="size", comecou="mean")
            .reindex(list(FAIXAS_VISUAL))
            .dropna(how="all")
        )
        if not por_faixa.empty:
            st.markdown("**Acerto por faixa até agora** (compare com o acerto no teste)")
            teste = {f["faixa"]: f["acerto_teste_pct"] for f in PACOTE["faixas"]}
            st.dataframe(
                pd.DataFrame(
                    {
                        "Faixa": [rotulo_faixa(f) for f in por_faixa.index],
                        "Previsões conferidas": por_faixa["previsoes"].astype(int).to_numpy(),
                        "Período crítico começou": por_faixa["comecou"]
                        .map("{:.0%}".format)
                        .to_numpy(),
                        "No teste": [
                            "—" if pd.isna(teste.get(f)) else f"{teste[f]:.0%}"
                            for f in por_faixa.index
                        ],
                    }
                ),
                hide_index=True,
                width="content",
            )

    icones = {
        "acerto": "✅ acerto",
        "falso alarme": "❌ falso alarme",
        "não avisou": "❌ não avisou",
        "aguardando": "⏳ aguardando",
        "já crítico": "🔴 já crítico",
        "fora do prazo": "⚪ fora do prazo",
    }
    niveis = {"critico": "Período crítico", "alerta": "Alerta", "normal": "Sem alerta"}
    risco = reg["exposicao"] if "exposicao" in reg else pd.Series("", index=reg.index)
    dispersao = reg["dispersao"] if "dispersao" in reg else pd.Series("", index=reg.index)
    tabela = pd.DataFrame(
        {
            "Feita em": reg["feita_em"].dt.strftime("%d/%m/%Y %H:%M"),
            "Válida até": reg["valida_ate"].dt.strftime(FMT_DATA),
            "Risco de concentração": risco.fillna("").map(lambda v: ROTULO_EXPOSICAO.get(v, "—")),
            "Dispersão prevista": dispersao.fillna("").map(
                lambda v: rotulo_dispersao(v) if v in DISPERSAO_VISUAL else "—"
            ),
            "Despacho": reg["nivel"].map(niveis),
            "Probabilidade": pd.to_numeric(reg["probabilidade"], errors="coerce").map(
                lambda v: "—" if pd.isna(v) else f"{v:.0%}"
            ),
            "Faixa": reg["faixa"].fillna("").map(lambda f: rotulo_faixa(f) if f else "—"),
            "Houve período crítico?": reg["houve_periodo_critico"]
            .map({True: "sim", False: "não"})
            .fillna("—"),
            "Resultado": reg["resultado"].map(icones),
            "Previsão do tempo": reg["previsao_tempo"].map({"True": "sim", "False": "não"}),
            "Modelo": reg["modelo"] + " · " + reg["modelo_sha"].str[:8],
        }
    ).iloc[::-1]
    st.dataframe(tabela, hide_index=True, width="stretch")
    st.caption(
        "Acerto = alertou e houve período crítico na janela, ou não alertou e não houve. "
        "O modelo de início só atua em horas calmas; com o estado já crítico, a previsão "
        "não é contada. Fora do prazo = registrada depois do fim da própria janela; também não "
        "conta. Retreinar muda o modelo (coluna Modelo). Risco e dispersão só existem "
        "nas previsões registradas a partir de 14/12."
    )


# ------------------------------------------------------------------ navegação
st.navigation(
    [
        st.Page(
            pagina_previsao_atual, title="Previsão atual", icon="🚦", url_path="agora", default=True
        ),
        st.Page(pagina_simulacao, title="Simulação (histórico)", icon="⏪", url_path="simulacao"),
        st.Page(pagina_linha_do_tempo, title="Linha do tempo", icon="📈", url_path="linha"),
        st.Page(pagina_auditoria, title="Auditoria", icon="🔎", url_path="auditoria"),
        st.Page(pagina_modelo, title="Sobre o modelo", icon="🧠", url_path="modelo"),
    ]
).run()

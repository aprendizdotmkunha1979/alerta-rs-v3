"""Construção do dataset do alerta de início de período crítico no RS (V3).

Garantias (inalteradas desde a V2):
  * grade horária contínua antes de qualquer lag/shift (validada por assert);
  * limiar do estado crítico calculado somente na faixa de treino;
  * purga temporal de 168h entre treino e teste (coluna `conjunto`);
  * preenchimento apenas para frente e com limite (sem bfill);
  * auditoria completa em data/processed/cleaning_history.json.

Mudanças V3 (simplificação):
  * sem o plano de despacho do ONS (vetado pelos mentores);
  * um único cenário: dados do ONS com LATENCIA_H de atraso;
  * um único alvo: `alvo_inicio_48h` — está calmo agora; fica crítico em até 48h?
    (vazio nas horas que já estão críticas; o modelo só treina nas horas calmas);
  * atributos novos de previsão do tempo já emitida (Open-Meteo Previous Runs):
    na hora t, só entram previsões publicadas até t - 24h (ver `atributos_previsao`);
  * camada de dispersão prevista (14/12): o índice de condições desfavoráveis à
    dispersão calculado com a previsão do tempo, para 0–24h e 24–48h à frente
    (colunas `disp_prev_*`). Mesma regra anti-vazamento. Não são atributos do modelo
    de despacho: entram na decisão do aviso à UBS (app_logica.py).

As horas finais, que ainda não têm o futuro conhecido, vão para
`horas_recentes.csv`, só para a previsão do app.
"""

import json
import sys

import numpy as np
import pandas as pd
from dateutil.easter import easter

from config import (
    AMPLITUDE_ALTA_C,
    CLEANING_HISTORY_PATH,
    CODIGOS_SUBSISTEMA_SUL,
    COL_ALVO,
    COL_ESTADO,
    COL_ESTADO_REAL,
    COL_TEMPO,
    COLUNAS_FORA_DO_MODELO,
    COLUNAS_LAG,
    COLUNAS_MEDIA,
    DATASET_PATH,
    DEFASAGEM_SERIES_DIARIAS,
    FRACAO_TREINO,
    GERACAO_DESLIGADA_MW,
    HORAS_DESFAVORAVEIS_ALERTA,
    HORAS_RECENTES_PATH,
    HORIZONTE_H,
    INDICE_DISPERSAO_DESFAVORAVEL,
    JANELA_AMPLITUDE_H,
    JANELA_ESTADO_H,
    JANELAS_MEDIA_H,
    LACUNA_LONGA_USINA_H,
    LAGS_H,
    LATENCIA_H,
    LIMIAR_MINIMO_MW,
    LIMITE_FFILL_DIARIO_H,
    LIMITE_FFILL_HORARIO_H,
    LIMITE_FFILL_USINA_H,
    LIMITES_FFILL_POR_COLUNA_H,
    NOITE_FIM_H,
    NOITE_INICIO_H,
    OFFSETS_PREVISAO_DIAS,
    PERCENTIL_ALVO,
    POLOS_CLIMA,
    POLOS_PREVISAO,
    PREFIXO_DISPERSAO,
    PROCESSED_DIR,
    PURGA_H,
    RAW_DIR,
    USINAS_ALVO,
    VENTO_FRACO_KMH,
)

# ------------------------------------------------------- mapeamento de fontes
MAPA_FONTES_SUL = {
    "Eólica": "sul_eolica_mw",
    "Fotovoltaica": "sul_solar_mw",
    "Hidráulica": "sul_hidraulica_mw",
    "Biomassa": "sul_biomassa_mw",
    "Nuclear": "sul_nuclear_mw",
}
FONTES_NAO_FOSSEIS = set(MAPA_FONTES_SUL)
COL_FOSSIL_SUL = "sul_termica_fossil_mw"
COL_ALVO_MW = "candiota_termica_mw"
COLUNAS_GERACAO = [*MAPA_FONTES_SUL.values(), COL_FOSSIL_SUL]

COLUNAS_DATA_CANDIDATAS = (
    "din_instante",
    "din_referenciautc",
    "data_referencia",
    "dat_referencia",
    "ear_data",
    "ena_data",
)

# Previsão do tempo: janelas à frente de t e a rodada usada em cada uma (config.py).
JANELAS_PREVISAO_H = ((0, 24), (24, 48))
FOLGA_PUBLICACAO_PREVISAO_H = 24  # previsão usada em t foi emitida até t - 24h
PREFIXO_PREVISAO = "prev_"
COL_SEM_PREVISAO = "previsao_sem_dado"


# ------------------------------------------------------------------ geração
def consolidar_rs_fossil(rs: pd.DataFrame) -> tuple[pd.Series, dict]:
    """Soma horária das térmicas fósseis do RS, tratando valores vazios por usina.

    `rs` tem colunas COL_TEMPO (hora), `usina` e `val_geracao`. Usina sem linha na
    hora conta como 0; linha com valor vazio segue a regra descrita em `config.py`.
    Retorna a soma (NaN onde alguma usina gerando ficou sem dado) e um resumo.
    """
    chave = [rs[COL_TEMPO], rs["usina"]]
    valores = rs.groupby(chave)["val_geracao"].sum(min_count=1).unstack("usina")  # noqa: PD010
    vazio = rs["val_geracao"].isna().groupby(chave).all().unstack("usina")  # noqa: PD010

    grade = pd.date_range(valores.index.min(), valores.index.max(), freq="h")
    valores = valores.reindex(grade)
    vazio = vazio.reindex(index=grade, columns=valores.columns).fillna(False).astype(bool)
    valores = valores.fillna(0.0).mask(vazio)  # sem linha = 0; linha vazia = NaN

    resumo: dict[str, dict] = {}
    for usina in valores.columns:
        serie = valores[usina]
        nulos = serie.isna()
        if not nulos.any():
            continue
        bloco = serie.notna().cumsum()  # cada lacuna herda o id do último valor válido
        tamanho = nulos.groupby(bloco).transform("sum")
        ultimo = serie.ffill()

        curta = nulos & (tamanho <= LIMITE_FFILL_USINA_H) & ultimo.notna()
        longa = nulos & (tamanho > LACUNA_LONGA_USINA_H)
        parada = nulos & ~curta & ~longa & (ultimo.fillna(0.0) <= GERACAO_DESLIGADA_MW)

        tratada = serie.copy()
        tratada[curta] = ultimo[curta]
        tratada[longa | parada] = 0.0
        valores[usina] = tratada

        lacunas_longas = [
            {
                "inicio": str(grupo.index.min()),
                "fim": str(grupo.index.max()),
                "horas": len(grupo),
                "ultimo_valor_mw": None
                if pd.isna(ultimo[grupo.index[0]])
                else round(float(ultimo[grupo.index[0]]), 2),
            }
            for _, grupo in serie[longa].groupby(bloco[longa])
        ]
        resumo[str(usina)] = {
            "valores_vazios": int(nulos.sum()),
            "repetidos_ultimo_valor": int(curta.sum()),
            "zerados_usina_parada": int(parada.sum()),
            "zerados_fora_de_operacao": int(longa.sum()),
            "horas_mantidas_nan": int(tratada.isna().sum()),
            "lacunas_longas": lacunas_longas,
        }

    total = valores.sum(axis=1, skipna=False).rename(COL_ALVO_MW)
    return total, resumo


def carregar_geracao_sul_e_rs() -> tuple[pd.DataFrame, dict]:
    """Lê os CSVs do ONS, filtra o Subsistema Sul e isola térmicas fósseis do RS."""
    arquivos = sorted((RAW_DIR / "geracao_horaria").glob("*.csv"))
    if not arquivos:
        msg = "Nenhum CSV encontrado em data/raw/geracao_horaria."
        raise FileNotFoundError(msg)

    colunas_uteis = {
        "din_instante",
        "id_subsistema",
        "id_estado",
        "nom_tipocombustivel",
        "val_geracao",
        "nom_usina",
        "id_ons",
        "ceg",
    }

    partes_sul, partes_rs = [], []
    total_linhas_brutas = total_nulos_imputados = linhas_sem_tipo = 0
    tipos_fossil: set[str] = set()
    usinas_rs_fosseis: set[str] = set()

    for arq in arquivos:
        df_mes = pd.read_csv(arq, sep=";", usecols=lambda c: c in colunas_uteis)
        total_linhas_brutas += len(df_mes)

        df_sul = df_mes[
            df_mes["id_subsistema"].astype(str).str.strip().isin(CODIGOS_SUBSISTEMA_SUL)
        ].copy()
        df_sul[COL_TEMPO] = pd.to_datetime(df_sul["din_instante"]).dt.floor("h")

        sem_tipo = df_sul["nom_tipocombustivel"].isna()
        linhas_sem_tipo += int(sem_tipo.sum())
        df_sul = df_sul[~sem_tipo].copy()
        df_sul["nom_tipocombustivel"] = df_sul["nom_tipocombustivel"].astype(str).str.strip()

        df_sul["fonte"] = df_sul["nom_tipocombustivel"].map(MAPA_FONTES_SUL).fillna(COL_FOSSIL_SUL)
        tipos_fossil |= set(
            df_sul.loc[df_sul["fonte"] == COL_FOSSIL_SUL, "nom_tipocombustivel"].unique()
        )

        if "nom_usina" not in df_sul:
            msg = f"{arq.name} sem a coluna nom_usina: não dá para isolar as usinas de Candiota."
            raise ValueError(msg)
        nome = df_sul["nom_usina"].astype(str).str.strip()
        mask_rs_fossil = (df_sul["id_estado"].astype(str).str.strip() == "RS") & (
            ~df_sul["nom_tipocombustivel"].isin(FONTES_NAO_FOSSEIS)
        )
        usinas_rs_fosseis |= set(nome[mask_rs_fossil])
        # Alvo desde 11/12: só as usinas a carvão de Candiota (USINAS_ALVO no config.py)
        mask_alvo = mask_rs_fossil & nome.str.upper().str.contains("|".join(USINAS_ALVO))
        rs = df_sul.loc[mask_alvo, [COL_TEMPO, "val_geracao"]].copy()
        rs["usina"] = nome[mask_alvo]
        partes_rs.append(rs)

        # Demais agregados do Sul: nulo vira 0 (efeito diluído em centenas de usinas)
        total_nulos_imputados += int(df_sul["val_geracao"].isna().sum())
        df_sul["val_geracao"] = df_sul["val_geracao"].fillna(0.0)
        agg_sul = df_sul.pivot_table(
            index=COL_TEMPO,
            columns="fonte",
            values="val_geracao",
            aggfunc="sum",
            fill_value=0.0,
        )
        partes_sul.append(agg_sul)

    df_geracao = pd.concat(partes_sul).fillna(0.0).groupby(level=0).sum().sort_index()
    for col in COLUNAS_GERACAO:
        if col not in df_geracao:
            df_geracao[col] = 0.0

    rs_todas = pd.concat(partes_rs, ignore_index=True)
    if rs_todas.empty:
        msg = f"Nenhuma usina com {USINAS_ALVO} no nome. Usinas fósseis do RS: {usinas_rs_fosseis}"
        raise ValueError(msg)
    rs_total, resumo_usinas = consolidar_rs_fossil(rs_todas)
    df_geracao[COL_ALVO_MW] = rs_total.reindex(df_geracao.index)
    fora = ~df_geracao.index.isin(rs_total.index)
    df_geracao.loc[fora, COL_ALVO_MW] = 0.0

    df_geracao.index.name = COL_TEMPO
    df_geracao = df_geracao.reset_index()

    stats = {
        "arquivos_geracao_processados": len(arquivos),
        "linhas_brutas_brasil": total_linhas_brutas,
        "valores_nulos_imputados_zero_sul": total_nulos_imputados,
        "valores_nulos_usinas_fosseis_rs": int(rs_todas["val_geracao"].isna().sum()),
        "horas_rs_fossil_incompletas_marcadas_nan": int(df_geracao[COL_ALVO_MW].isna().sum()),
        "tratamento_vazios_rs_por_usina": resumo_usinas,
        "linhas_sul_sem_tipo_combustivel_descartadas": linhas_sem_tipo,
        "tipos_combustivel_classificados_como_fossil": sorted(tipos_fossil),
        "horas_consolidadas_sul_rs": len(df_geracao),
        "escopo_alvo": f"usinas fósseis do RS com {list(USINAS_ALVO)} no nome (Candiota)",
        "usinas_alvo": sorted(set(rs_todas["usina"])),
        "usinas_rs_fosseis_fora_do_alvo": sorted(usinas_rs_fosseis - set(rs_todas["usina"])),
    }
    return df_geracao, stats


def carregar_cmo_sul_horario() -> pd.DataFrame:
    """Agrega o CMO semi-horário do Subsistema Sul para média horária."""
    arquivos = sorted((RAW_DIR / "cmo_semi_horario").glob("*.csv"))
    if not arquivos:
        msg = "Nenhum CSV encontrado em data/raw/cmo_semi_horario."
        raise FileNotFoundError(msg)
    df = pd.concat([pd.read_csv(a, sep=";") for a in arquivos], ignore_index=True)

    df_sul = df[df["id_subsistema"].astype(str).str.strip().isin(CODIGOS_SUBSISTEMA_SUL)].copy()
    df_sul[COL_TEMPO] = pd.to_datetime(df_sul["din_instante"]).dt.floor("h")

    return (
        df_sul.groupby(COL_TEMPO)["val_cmo"]
        .mean()
        .reset_index()
        .rename(columns={"val_cmo": "sul_cmo_r_mwh"})
    )


# --------------------------------------------------------------- séries diárias
def detectar_coluna_data(df: pd.DataFrame, pasta: str) -> str:
    """Escolhe a coluna de data de forma determinística."""
    for col in COLUNAS_DATA_CANDIDATAS:
        if col in df.columns:
            return col
    heuristica = [c for c in df.columns if "data" in c.lower() or "instante" in c.lower()]
    if len(heuristica) == 1:
        return heuristica[0]
    msg = f"Coluna de data ausente/ambígua em '{pasta}'. Colunas: {list(df.columns)}"
    raise ValueError(msg)


def carregar_serie_diaria_sul(pasta: str, prefixo: str) -> pd.DataFrame:
    """Lê séries diárias do ONS (Carga, EAR, ENA) com defasagem anti-leakage."""
    arquivos = sorted((RAW_DIR / pasta).glob("*.csv"))
    if not arquivos:
        print(f"  [Aviso] Nenhum ficheiro encontrado em {pasta}.")
        return pd.DataFrame()

    df = pd.concat([pd.read_csv(a, sep=";") for a in arquivos], ignore_index=True)

    mask_sul = pd.Series(False, index=df.index)
    if "id_subsistema" in df.columns:
        mask_sul |= (
            df["id_subsistema"].astype(str).str.strip().str.upper().isin(CODIGOS_SUBSISTEMA_SUL)
        )
    if "nom_subsistema" in df.columns:
        mask_sul |= df["nom_subsistema"].astype(str).str.strip().str.upper() == "SUL"

    df_sul = df[mask_sul].copy()
    if df_sul.empty:
        print(f"  [Aviso] Nenhuma linha do Sul encontrada em {pasta}.")
        return pd.DataFrame()

    col_data = detectar_coluna_data(df_sul, pasta)
    df_sul["data_referencia"] = pd.to_datetime(df_sul[col_data]).dt.normalize() + (
        pd.Timedelta(days=DEFASAGEM_SERIES_DIARIAS)
    )

    colunas_numericas = [
        c for c in df_sul.select_dtypes(include="number").columns if df_sul[c].notna().any()
    ]
    diario = df_sul.groupby("data_referencia")[colunas_numericas].mean().reset_index()
    return diario.rename(columns={c: f"{prefixo}_{c}" for c in colunas_numericas})


# ------------------------------------------------------------------------ clima
def carregar_clima_rs() -> tuple[pd.DataFrame, dict]:
    """Clima OBSERVADO dos polos de POLOS_CLIMA (desde 11/12, só Candiota), grade contínua.

    Os arquivos têm o polo no nome (clima_horario_<polo>.csv e clima_recente_<polo>.csv).
    """
    arquivos = sorted(
        a for a in (RAW_DIR / "clima_rs").glob("*.csv") if a.stem.rsplit("_", 1)[-1] in POLOS_CLIMA
    )
    if not arquivos:
        msg = "Nenhum CSV encontrado em data/raw/clima_rs."
        raise FileNotFoundError(msg)
    df = pd.concat([pd.read_csv(a, sep=";") for a in arquivos], ignore_index=True)
    df[COL_TEMPO] = pd.to_datetime(df["time"]).dt.floor("h")

    clima = (
        df.groupby(COL_TEMPO)
        .agg(
            rs_temp_media_c=("temperature_2m", "mean"),
            rs_temp_min_c=("temperature_2m", "min"),
            rs_umidade_media_pct=("relative_humidity_2m", "mean"),
            rs_vento_medio_kmh=("wind_speed_10m", "mean"),
            rs_pressao_hpa=("surface_pressure", "mean"),
        )
        .sort_index()
    )

    ultima_valida = clima.dropna(how="all").index.max()
    cauda_descartada = int((clima.index > ultima_valida).sum())
    clima = clima.loc[:ultima_valida]

    grade = pd.date_range(clima.index.min(), clima.index.max(), freq="h")
    horas_faltantes = int(len(grade) - len(clima))
    clima = clima.reindex(grade)
    clima.index.name = COL_TEMPO

    stats = {
        "clima_horas_cauda_nula_descartadas": cauda_descartada,
        "clima_horas_faltantes_na_grade": horas_faltantes,
    }
    return clima.reset_index(), stats


def indice_dispersao(
    vento_kmh: pd.Series, temp_c: pd.Series, hora: pd.Series
) -> tuple[pd.Series, pd.Series]:
    """Índice heurístico 0-3 de condições desfavoráveis à dispersão (1 ponto cada):
    vento fraco, amplitude térmica alta nas últimas 24h e janela noturna. Devolve o
    índice e a amplitude.

    Usado igual para o clima observado e para a previsão, para os dois serem comparáveis.
    A amplitude olha só para trás (horas <= τ), então não puxa nada do futuro de τ.
    """
    j = JANELA_AMPLITUDE_H
    amplitude = temp_c.rolling(j, min_periods=j).max() - temp_c.rolling(j, min_periods=j).min()
    vento_fraco = (vento_kmh < VENTO_FRACO_KMH).astype(int)
    alta_amplitude = (amplitude > AMPLITUDE_ALTA_C).astype(int)
    noturno = ((hora >= NOITE_INICIO_H) | (hora <= NOITE_FIM_H)).astype(int)
    valido = vento_kmh.notna() & amplitude.notna()
    return (vento_fraco + alta_amplitude + noturno).where(valido), amplitude


def adicionar_indice_dispersao(df: pd.DataFrame) -> pd.DataFrame:
    """Índice heurístico 0-3 OBSERVADO (clima de agora em Candiota)."""
    indice, amplitude = indice_dispersao(
        df["rs_vento_medio_kmh"], df["rs_temp_media_c"], df[COL_TEMPO].dt.hour
    )
    df["rs_amplitude_termica_24h"] = amplitude
    df["rs_indice_inversao_termica"] = indice
    return df


# --------------------------------------------------------- previsão do tempo
SERIES_PREVISAO = {
    # nome do atributo: (variável da API, tipo de polo ou None = todos)
    "temp_termico_c": ("temperature_2m", "termico"),
    "chuva_mm_h": ("precipitation", None),
    "vento100_eolico_kmh": ("wind_speed_100m", "eolico"),
    "vento10_termico_kmh": ("wind_speed_10m", "termico"),  # dispersão (14/12)
}


def carregar_previsao_clima() -> tuple[pd.DataFrame | None, dict]:
    """Séries horárias de previsão já emitida, por rodada (previous_dayN), na grade contínua.

    Devolve uma coluna por série e rodada, ex.: `temp_termico_c_d2` = temperatura média
    dos polos térmicos prevista 2 dias antes da hora a que se refere.
    """
    # Só os polos do config.py (um previsao_canoas.csv antigo na pasta é ignorado)
    arquivos = sorted(
        a
        for a in (RAW_DIR / "previsao_clima_rs").glob("previsao_*.csv")
        if a.stem.removeprefix("previsao_") in POLOS_PREVISAO
    )
    if not arquivos:
        print("  [Aviso] Sem previsões em data/raw/previsao_clima_rs: rode ingest_previsao.py.")
        return None, {"previsao_usada": False}
    df = pd.concat([pd.read_csv(a, sep=";") for a in arquivos], ignore_index=True)
    df[COL_TEMPO] = pd.to_datetime(df["time"]).dt.floor("h")

    series = {}
    for nome, (variavel, tipo) in SERIES_PREVISAO.items():
        parte = df if tipo is None else df[df["tipo_polo"] == tipo]
        for n in OFFSETS_PREVISAO_DIAS:
            coluna = f"{variavel}_previous_day{n}"
            if coluna in parte:
                series[f"{nome}_d{n}"] = parte.groupby(COL_TEMPO)[coluna].mean()
    previsao = pd.DataFrame(series).sort_index()
    grade = pd.date_range(previsao.index.min(), previsao.index.max(), freq="h")
    previsao = previsao.reindex(grade)
    previsao.index.name = COL_TEMPO

    stats = {
        "previsao_usada": True,
        "previsao_inicio": str(previsao.dropna(how="all").index.min()),
        "previsao_fim": str(previsao.dropna(how="all").index.max()),
        "previsao_pct_vazio_por_serie": {
            c: round(float(previsao[c].isna().mean()) * 100, 1) for c in previsao.columns
        },
    }
    if not any(c.startswith("vento10_termico_kmh_d") for c in previsao.columns):
        print(
            "  [Aviso] A previsão não tem wind_speed_10m: a dispersão prevista fica vazia. "
            "Rode o ingest_previsao.py de novo."
        )
    return previsao, stats


def indice_dispersao_previsto(previsao: pd.DataFrame, n: int) -> pd.Series | None:
    """Índice 0-3 previsto para cada hora τ pela rodada de n dias antes (None se faltar).

    Cada valor usa só a rodada n nas horas <= τ (amplitude olha para trás), todas emitidas
    até τ - 24n: a mesma garantia dos outros atributos de previsão.
    """
    temp = previsao.get(f"temp_termico_c_d{n}")
    vento = previsao.get(f"vento10_termico_kmh_d{n}")
    if temp is None or vento is None:
        return None
    indice, _ = indice_dispersao(vento, temp, pd.Series(previsao.index.hour, index=previsao.index))
    return indice


def atributos_previsao(previsao: pd.DataFrame) -> pd.DataFrame:
    """Média prevista para as janelas (t, t+24] e (t+24, t+48], indexada pela hora t.

    Também calcula a camada de dispersão prevista em cada janela:
        disp_prev_horas_*: horas com índice previsto >= INDICE_DISPERSAO_DESFAVORAVEL;
        disp_prev_max_*:   índice máximo previsto.

    Regra anti-vazamento: a janela que termina em t+b usa a rodada de N dias antes; a
    hora τ <= t+b foi prevista em τ - 24N <= t + b - 24N. Exigimos t + b - 24N <= t - 24
    (previsão publicada há pelo menos 24h na hora t). O assert garante isso.
    """
    assert previsao.index.to_series().diff().dropna().eq(pd.Timedelta(hours=1)).all()
    saida = pd.DataFrame(index=previsao.index)
    for (a, b), n in zip(JANELAS_PREVISAO_H, OFFSETS_PREVISAO_DIAS, strict=True):
        assert b - 24 * n <= -FOLGA_PUBLICACAO_PREVISAO_H, "previsão ainda não publicada"
        largura = b - a
        minimo = int(largura * 0.75)
        for nome in SERIES_PREVISAO:
            serie = previsao.get(f"{nome}_d{n}")
            if serie is None:
                continue
            media = serie.rolling(largura, min_periods=minimo).mean()
            saida[f"{PREFIXO_PREVISAO}{nome}_{a}a{b}h"] = media.shift(-b)  # (t+a, t+b]

        indice = indice_dispersao_previsto(previsao, n)
        if indice is None:
            continue
        desfavoravel = (indice >= INDICE_DISPERSAO_DESFAVORAVEL).astype(float).where(indice.notna())
        # média x largura: com alguma hora faltando, estima as horas da janela inteira
        horas = desfavoravel.rolling(largura, min_periods=minimo).mean() * largura
        saida[f"{PREFIXO_DISPERSAO}horas_{a}a{b}h"] = horas.round().shift(-b)
        maximo = indice.rolling(largura, min_periods=minimo).max()
        saida[f"{PREFIXO_DISPERSAO}max_{a}a{b}h"] = maximo.shift(-b)
    return saida.reset_index()


def concordancia_dispersao(previsao: pd.DataFrame, observado: pd.DataFrame) -> dict:
    """Quanto o índice PREVISTO (rodada de 2 dias antes) concorda com o OBSERVADO na mesma hora.

    Não valida a concentração de poluentes (não há medição pública horária em Candiota),
    mas mostra se a previsão do tempo antecipa as condições que o índice observado marca.
    """
    indice = indice_dispersao_previsto(previsao, OFFSETS_PREVISAO_DIAS[0])
    if indice is None:
        return {"disponivel": False}
    obs = observado.set_index(COL_TEMPO)["rs_indice_inversao_termica"]
    par = pd.DataFrame({"previsto": indice, "observado": obs}).dropna()
    if par.empty:
        return {"disponivel": False}
    corte = INDICE_DISPERSAO_DESFAVORAVEL
    prev_d, obs_d = par["previsto"] >= corte, par["observado"] >= corte
    acertos = int((prev_d & obs_d).sum())
    return {
        "disponivel": True,
        "rodada_dias_antes": OFFSETS_PREVISAO_DIAS[0],
        "horas_comparadas": len(par),
        "pct_horas_desfavoraveis_observadas": round(float(obs_d.mean()) * 100, 1),
        "concordancia_pct": round(float((prev_d == obs_d).mean()) * 100, 1),
        "sensibilidade_pct": round(acertos / max(int(obs_d.sum()), 1) * 100, 1),
        "precisao_pct": round(acertos / max(int(prev_d.sum()), 1) * 100, 1),
        "indice_igual_pct": round(float((par["previsto"] == par["observado"]).mean()) * 100, 1),
    }


# -------------------------------------------------------------------- calendário
def calcular_feriados(anos: range) -> set[pd.Timestamp]:
    """Feriados nacionais, móveis e 20/09 (Revolução Farroupilha no RS)."""
    feriados: set[pd.Timestamp] = set()
    for ano in anos:
        fixos = [
            (1, 1),
            (4, 21),
            (5, 1),
            (9, 7),
            (9, 20),
            (10, 12),
            (11, 2),
            (11, 15),
            (12, 25),
        ]
        if ano >= 2024:
            fixos.append((11, 20))
        feriados |= {pd.Timestamp(ano, m, d) for m, d in fixos}
        pascoa = pd.Timestamp(easter(ano))
        feriados |= {pascoa + pd.Timedelta(days=d) for d in (-48, -47, -2, 60)}
    return feriados


def adicionar_calendario(df: pd.DataFrame) -> pd.DataFrame:
    """Calendário de t e dos próximos 2 dias (o calendário futuro é conhecido)."""
    tempo = df[COL_TEMPO]
    df["hora"] = tempo.dt.hour
    df["dia_semana"] = tempo.dt.day_of_week
    df["mes"] = tempo.dt.month
    df["fim_de_semana"] = (df["dia_semana"] >= 5).astype(int)
    # Sazonalidade contínua (dezembro fica perto de janeiro)
    dia_ano = tempo.dt.day_of_year
    df["sazonal_sen"] = np.sin(2 * np.pi * dia_ano / 365.25)
    df["sazonal_cos"] = np.cos(2 * np.pi * dia_ano / 365.25)

    anos = range(tempo.dt.year.min(), tempo.dt.year.max() + 2)
    feriados = calcular_feriados(anos)
    dia = tempo.dt.normalize()
    df["feriado"] = dia.isin(feriados).astype(int)
    proximos = [dia + pd.Timedelta(days=d) for d in (1, 2)]
    df["feriados_proximos_2d"] = sum(p.isin(feriados).astype(int) for p in proximos)
    df["dias_uteis_proximos_2d"] = sum(
        ((p.dt.day_of_week < 5) & ~p.isin(feriados)).astype(int) for p in proximos
    )
    return df


# ------------------------------------------------------------------ preenchimento
def preencher_com_limite(
    df: pd.DataFrame, horarias: list[str], diarias: list[str]
) -> dict[str, int]:
    """Forward-fill limitado (sem bfill) e contagem auditada por coluna."""
    preenchidos: dict[str, int] = {}
    for colunas, limite in (
        (horarias, LIMITE_FFILL_HORARIO_H),
        (diarias, LIMITE_FFILL_DIARIO_H),
    ):
        for col in colunas:
            antes = int(df[col].isna().sum())
            df[col] = df[col].ffill(limit=LIMITES_FFILL_POR_COLUNA_H.get(col, limite))
            ganho = antes - int(df[col].isna().sum())
            if ganho:
                preenchidos[col] = ganho
    return preenchidos


# ------------------------------------------------------------------ features
def construir_features(df: pd.DataFrame, latencia: int) -> pd.DataFrame:
    """Calendário, lags e médias móveis sobre a grade horária contínua."""
    df = df.sort_values(COL_TEMPO).reset_index(drop=True)

    passos = df[COL_TEMPO].diff().dropna()
    assert (passos == pd.Timedelta(hours=1)).all(), (
        "Grade horária não contínua: shift()/lags não corresponderiam a horas reais."
    )

    df["_geracao_obs"] = df[COL_ALVO_MW]  # série real, só para o limiar e o alvo

    if latencia > 0:
        # Tudo que vem do ONS chega atrasado; clima observado e previsão não.
        colunas_ons = [c for c in (COL_ALVO_MW, "sul_cmo_r_mwh", *COLUNAS_GERACAO) if c in df] + [
            c for c in df.columns if c.startswith(("sul_carga_", "sul_ear_", "sul_ena_"))
        ]
        for col in colunas_ons:
            df[col] = df[col].shift(latencia)

    df = adicionar_calendario(df)
    df = adicionar_indice_dispersao(df)

    for col in COLUNAS_LAG:
        for lag in LAGS_H:
            df[f"{col}_lag_{lag}h"] = df[col].shift(lag)

    for col in COLUNAS_MEDIA:
        for janela in JANELAS_MEDIA_H:
            df[f"{col}_media_{janela}h"] = df[col].rolling(janela, min_periods=janela).mean()

    # Tendência da térmica do RS (árvores não calculam diferenças sozinhas)
    gen = df[COL_ALVO_MW]
    media_estado = gen.rolling(JANELA_ESTADO_H, min_periods=JANELA_ESTADO_H).mean()
    df[f"{COL_ALVO_MW}_delta_6h"] = gen - gen.shift(6)
    df[f"{COL_ALVO_MW}_delta_24h"] = gen - gen.shift(24)
    df[f"{COL_ALVO_MW}_media_{JANELA_ESTADO_H}h_delta_24h"] = media_estado - media_estado.shift(24)
    return df


def _max_futuro(serie: pd.Series, horizonte: int) -> pd.Series:
    """max de serie em (t, t+horizonte]; NaN se faltar qualquer hora da janela."""
    invertida = pd.Series(serie.to_numpy()[::-1])
    janela = invertida.rolling(horizonte, min_periods=horizonte).max()
    return pd.Series(janela.to_numpy()[::-1], index=serie.index).shift(-1)


def calcular_estado_e_alvo(grade: pd.DataFrame, limiar: float) -> pd.DataFrame:
    """Estado "dia crítico" que a UBS conhece agora e o alvo de início.

    O estado atual vem da série como observada (com o atraso do ONS); o futuro vem da
    série real. Alvo (só horas calmas): o estado real fica crítico em (t, t+48h]?
    Nas horas já críticas o alvo fica vazio.

    Também devolve o estado real em t (COL_ESTADO_REAL), usado só pelo train.py para
    contar os inícios reais do teste. Não é atributo (ver COLUNAS_FORA_DO_MODELO).
    """
    j = JANELA_ESTADO_H
    media_real = grade["_geracao_obs"].rolling(j, min_periods=j).mean()
    media_obs = grade[COL_ALVO_MW].rolling(j, min_periods=j).mean()
    estado_real = (media_real > limiar).astype(float).where(media_real.notna())
    estado_obs = (media_obs > limiar).astype(float).where(media_obs.notna())

    futuro = _max_futuro(estado_real, HORIZONTE_H)
    alvo = (futuro == 1).astype(float).where(futuro.notna() & (estado_obs == 0))

    grupo = (estado_obs != estado_obs.shift()).cumsum()
    horas_no_estado = (grupo.groupby(grupo).cumcount() + 1).where(estado_obs.notna())

    return pd.DataFrame(
        {
            COL_TEMPO: grade[COL_TEMPO],
            COL_ESTADO: estado_obs,
            COL_ESTADO_REAL: estado_real,
            "horas_no_estado_atual": horas_no_estado,
            COL_ALVO: alvo,
            "_janela_futura_completa": futuro.notna(),
        }
    )


def resumir_alvo(df: pd.DataFrame) -> dict:
    """Horas calmas e % que viram crítico em até 48h, por conjunto."""
    resumo = {}
    for conjunto in ("treino", "teste"):
        calmas = df[(df["conjunto"] == conjunto) & (df[COL_ESTADO] == 0)]
        resumo[conjunto] = {
            "horas_calmas": len(calmas),
            "horas_com_inicio_em_48h": int(calmas[COL_ALVO].sum()),
            "pct_inicio": round(float(calmas[COL_ALVO].mean()) * 100, 2) if len(calmas) else None,
            "horas_criticas": int((df["conjunto"] == conjunto).sum() - len(calmas)),
        }
    return resumo


def resumir_dispersao(df: pd.DataFrame) -> dict:
    """% das horas (com previsão) em que a dispersão prevista para 48h foi desfavorável."""
    cols = [f"{PREFIXO_DISPERSAO}horas_{a}a{b}h" for a, b in JANELAS_PREVISAO_H]
    if not all(c in df for c in cols):
        return {"disponivel": False}
    horas = df[cols]
    com_previsao = horas.notna().all(axis=1)
    desfavoravel = (horas >= HORAS_DESFAVORAVEIS_ALERTA).any(axis=1)
    critico = df[COL_ESTADO] == 1
    return {
        "disponivel": True,
        "horas_com_dispersao_prevista": int(com_previsao.sum()),
        "pct_desfavoravel": round(float(desfavoravel[com_previsao].mean()) * 100, 1)
        if com_previsao.any()
        else None,
        "pct_desfavoravel_em_periodo_critico": round(
            float(desfavoravel[com_previsao & critico].mean()) * 100, 1
        )
        if (com_previsao & critico).any()
        else None,
    }


def auditar_nulos(df: pd.DataFrame) -> dict:
    """Explica as linhas que o dropna vai remover, agrupando lags/médias na coluna base."""
    nulos = df.isna()
    por_coluna = {c: int(n) for c, n in nulos.sum().items() if n > 0}

    def origem(col: str) -> str:
        if col == "_geracao_obs":
            return COL_ALVO_MW
        for marcador in ("_lag_", "_media_"):
            if marcador in col:
                return col.split(marcador)[0]
        return col

    por_origem: dict[str, int] = {}
    for base, cols in pd.Series(nulos.columns, index=nulos.columns).groupby(origem):
        n = int(nulos[list(cols)].any(axis=1).sum())
        if n:
            por_origem[base] = n

    return {
        "nulos_por_coluna_antes_dropna": por_coluna,
        "linhas_removidas_por_origem": dict(sorted(por_origem.items(), key=lambda kv: -kv[1])),
        "linhas_removidas_total": int(nulos.any(axis=1).sum()),
    }


def definir_limiar_e_conjuntos(df: pd.DataFrame) -> tuple[pd.DataFrame, float, dict]:
    """Limiar do estado crítico (percentil só do treino) e marcação treino/purga/teste."""
    df = df.reset_index(drop=True)
    n_treino = int(len(df) * FRACAO_TREINO)
    t_corte = df[COL_TEMPO].iloc[n_treino - 1]
    t_inicio_teste = t_corte + pd.Timedelta(hours=PURGA_H)

    treino_mask = df[COL_TEMPO] <= t_corte
    limiar = float(df.loc[treino_mask, "_geracao_obs"].quantile(PERCENTIL_ALVO))
    limiar = max(limiar, LIMIAR_MINIMO_MW)

    df["conjunto"] = "teste"
    df.loc[df[COL_TEMPO] <= t_inicio_teste, "conjunto"] = "purga"
    df.loc[treino_mask, "conjunto"] = "treino"
    info = {"corte_treino": str(t_corte), "inicio_teste_minimo": str(t_inicio_teste)}
    return df.drop(columns=["_geracao_obs"]), limiar, info


def salvar_horas_recentes(
    antes_dropna: pd.DataFrame,
    estados: pd.DataFrame,
    obrigatorias: list[str],
    fim_dataset: pd.Timestamp,
) -> dict:
    """Horas posteriores ao fim do dataset (sem futuro conhecido), só para o app."""
    exigidas = [c for c in obrigatorias if c != "_geracao_obs"]
    recentes = antes_dropna[antes_dropna[COL_TEMPO] > fim_dataset].dropna(subset=exigidas)
    recentes = recentes.drop(columns=["_geracao_obs"]).merge(
        estados[[COL_TEMPO, COL_ESTADO, "horas_no_estado_atual"]], on=COL_TEMPO, how="left"
    )
    recentes = recentes.dropna(subset=[COL_ESTADO, "horas_no_estado_atual"])
    for col in (COL_ESTADO, "horas_no_estado_atual", "rs_indice_inversao_termica"):
        recentes[col] = recentes[col].astype(int)

    recentes.to_csv(HORAS_RECENTES_PATH, index=False)
    return {
        "arquivo": str(HORAS_RECENTES_PATH),
        "horas": len(recentes),
        "inicio": str(recentes[COL_TEMPO].min()) if len(recentes) else None,
        "fim": str(recentes[COL_TEMPO].max()) if len(recentes) else None,
        "fim_dados_brutos": str(antes_dropna[COL_TEMPO].max()),
    }


# ----------------------------------------------------------------------- pipeline
def executar_pipeline(latencia: int = LATENCIA_H) -> None:
    print("1/6 Geração horária do Subsistema Sul e térmicas do RS...")
    df_base, stats = carregar_geracao_sul_e_rs()

    print("2/6 CMO semi-horário do Sul...")
    df_cmo = carregar_cmo_sul_horario()

    print("3/6 Séries diárias (Carga, EAR e ENA)...")
    diarios = {
        "carga_energia": carregar_serie_diaria_sul("carga_energia", "sul_carga"),
        "ear_subsistema": carregar_serie_diaria_sul("ear_subsistema", "sul_ear"),
        "ena_subsistema": carregar_serie_diaria_sul("ena_subsistema", "sul_ena"),
    }

    print(f"4/6 Clima observado ({', '.join(POLOS_CLIMA)})...")
    df_clima, stats_clima = carregar_clima_rs()
    stats.update(stats_clima)

    print("5/6 Previsão do tempo já emitida (Open-Meteo Previous Runs)...")
    previsao, stats_prev = carregar_previsao_clima()
    stats.update(stats_prev)

    inicio = max(df_base[COL_TEMPO].min(), df_clima[COL_TEMPO].min())
    # Com latência L, a hora t só usa dados do ONS até t - L: a grade pode ir L horas
    # além do último dado publicado (até a hora atual), sem nenhum valor do futuro.
    fim = min(df_base[COL_TEMPO].max() + pd.Timedelta(hours=latencia), df_clima[COL_TEMPO].max())
    stats["fim_geracao_ons"] = str(df_base[COL_TEMPO].max())
    atraso_agora = pd.Timestamp.now().floor("h") - df_base[COL_TEMPO].max()
    stats["atraso_ons_medido_h"] = round(atraso_agora.total_seconds() / 3600, 1)
    if atraso_agora > pd.Timedelta(hours=latencia):
        print(
            f"  [Aviso] O ONS está {stats['atraso_ons_medido_h']:.0f}h atrasado, mais que "
            f"LATENCIA_H = {latencia}h: a previsão atual vai parar antes de agora. Rode o "
            "ingest.py ou aumente LATENCIA_H no config.py."
        )
    stats["fim_clima"] = str(df_clima[COL_TEMPO].max())
    grade = pd.DataFrame({COL_TEMPO: pd.date_range(inicio, fim, freq="h")})

    df_m = grade.merge(df_base, on=COL_TEMPO, how="left")
    df_m = df_m.merge(df_cmo, on=COL_TEMPO, how="left")
    df_m = df_m.merge(df_clima, on=COL_TEMPO, how="left")

    df_m["data_referencia"] = df_m[COL_TEMPO].dt.normalize()
    colunas_diarias: list[str] = []
    for df_d in diarios.values():
        if not df_d.empty:
            df_m = df_m.merge(df_d, on="data_referencia", how="left")
            colunas_diarias += [c for c in df_d.columns if c != "data_referencia"]
    df_m = df_m.drop(columns=["data_referencia"])

    stats["horas_na_grade"] = len(df_m)
    stats["horas_sem_registro_de_geracao"] = int(df_m[COL_ALVO_MW].isna().sum())

    vazias = [c for c in df_m.columns if df_m[c].isna().all()]

    def _constante(serie: pd.Series) -> bool:
        valores = serie.dropna()
        return bool((valores == valores.iloc[0]).all())

    constantes = [
        c for c in df_m.columns if c not in vazias and c != COL_TEMPO and _constante(df_m[c])
    ]
    df_m = df_m.drop(columns=vazias + constantes)
    colunas_diarias = [c for c in colunas_diarias if c in df_m]

    horarias = [c for c in df_m.columns if c not in {COL_TEMPO, COL_ALVO_MW, *colunas_diarias}]
    preenchidos = preencher_com_limite(df_m, horarias, colunas_diarias)

    print(f"6/6 Atributos e alvo de início em até {HORIZONTE_H}h (limiar só no treino)...")
    df_f = construir_features(df_m, latencia)

    # Previsão: pode faltar (antes de jan/2024): fica NaN + indicador, sem derrubar a linha.
    # A camada de dispersão (disp_prev_*) segue a mesma regra.
    colunas_previsao: list[str] = []
    concordancia = {"disponivel": False}
    if previsao is not None:
        df_f = df_f.merge(atributos_previsao(previsao), on=COL_TEMPO, how="left")
        colunas_prev = [c for c in df_f.columns if c.startswith(PREFIXO_PREVISAO)]
        df_f[COL_SEM_PREVISAO] = df_f[colunas_prev].isna().any(axis=1).astype(int)
        colunas_disp = [c for c in df_f.columns if c.startswith(PREFIXO_DISPERSAO)]
        colunas_previsao = [*colunas_prev, COL_SEM_PREVISAO, *colunas_disp]
        concordancia = concordancia_dispersao(previsao, df_f)
    obrigatorias = [c for c in df_f.columns if c not in colunas_previsao]

    linhas_antes = len(df_f)
    auditoria_nulos = auditar_nulos(df_f[obrigatorias])
    antes_dropna = df_f.copy()  # horas recentes (sem futuro) vão para a previsão do app
    grade = df_f[[COL_TEMPO, "_geracao_obs", COL_ALVO_MW]].copy()
    df_f = df_f.dropna(subset=obrigatorias).reset_index(drop=True)
    df_f, limiar, info_split = definir_limiar_e_conjuntos(df_f)
    df_f["rs_indice_inversao_termica"] = df_f["rs_indice_inversao_termica"].astype(int)

    # Estado e alvo precisam do limiar e da grade contínua (janela futura de horas reais)
    estados = calcular_estado_e_alvo(grade, limiar)
    df_f = df_f.merge(estados, on=COL_TEMPO, how="left")
    completa = df_f["_janela_futura_completa"].fillna(False).astype(bool)
    valida = df_f[COL_ESTADO].notna() & completa
    sem_janela = int((~valida).sum())
    df_f = df_f[valida].drop(columns=["_janela_futura_completa"]).reset_index(drop=True)
    for col in (COL_ESTADO, "horas_no_estado_atual"):
        df_f[col] = df_f[col].astype(int)
    for conjunto in ("treino", "purga", "teste"):
        info_split[f"linhas_{conjunto}"] = int((df_f["conjunto"] == conjunto).sum())
    info_split["inicio_teste"] = str(df_f.loc[df_f["conjunto"] == "teste", COL_TEMPO].min())

    features_modelo = [c for c in df_f.columns if c not in COLUNAS_FORA_DO_MODELO]
    assert COL_ESTADO_REAL not in features_modelo, "estado real não pode ser atributo"
    assert not any(c.startswith(PREFIXO_DISPERSAO) for c in features_modelo), (
        "a camada de dispersão não é atributo do modelo de despacho"
    )
    # O estado real pode faltar (lacuna na geração real): só a contagem de eventos usa.
    checar = [c for c in df_f.columns if c not in {*colunas_previsao, COL_ALVO, COL_ESTADO_REAL}]
    assert df_f[checar].isna().sum().sum() == 0, "Dataset final contém nulos."
    assert df_f.loc[df_f[COL_ESTADO] == 0, COL_ALVO].notna().all(), "Hora calma sem alvo."

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    df_f.to_csv(DATASET_PATH, index=False)
    info_recentes = salvar_horas_recentes(
        antes_dropna, estados, obrigatorias, df_f[COL_TEMPO].max()
    )

    historico = {
        **stats,
        "versao": "V3",
        "parametros": {
            "horizonte_h": HORIZONTE_H,
            "percentil_limiar": PERCENTIL_ALVO,
            "piso_limiar_mw": LIMIAR_MINIMO_MW,
            "purga_h": PURGA_H,
            "latencia_dados_ons_h": latencia,
            "limite_ffill_horario_h": LIMITE_FFILL_HORARIO_H,
            "limites_ffill_por_coluna_h": LIMITES_FFILL_POR_COLUNA_H,
            "limite_ffill_diario_h": LIMITE_FFILL_DIARIO_H,
            "janelas_media_h": list(JANELAS_MEDIA_H),
            "lags_h": list(LAGS_H),
            "plano_ons": "não usado (vetado pelos mentores)",
            "previsao_tempo_folga_publicacao_h": FOLGA_PUBLICACAO_PREVISAO_H,
            "dispersao_indice_desfavoravel": INDICE_DISPERSAO_DESFAVORAVEL,
            "dispersao_horas_desfavoraveis_alerta": HORAS_DESFAVORAVEIS_ALERTA,
        },
        "valores_preenchidos_ffill_por_coluna": preenchidos,
        "colunas_removidas_100pct_vazias": vazias,
        "colunas_removidas_constantes": constantes,
        "linhas_apos_features_antes_dropna": linhas_antes,
        "linhas_removidas_por_nulos": linhas_antes - len(df_f),
        "linhas_removidas_sem_janela_futura_completa": sem_janela,
        **auditoria_nulos,
        "linhas_finais_dataset_ml": len(df_f),
        "periodo_inicio": str(df_f[COL_TEMPO].min()),
        "periodo_fim": str(df_f[COL_TEMPO].max()),
        "coluna_alvo": COL_ALVO,
        "definicao_alvo": (
            f"hora calma (média de {JANELA_ESTADO_H}h observada abaixo do limiar) em que a "
            f"média real fica acima do limiar em algum momento das próximas {HORIZONTE_H}h"
        ),
        "limiar_acionamento_critico_mw": round(limiar, 2),
        "divisao_temporal": info_split,
        "alvo_por_conjunto": resumir_alvo(df_f),
        "horas_com_previsao_tempo_pct": round(
            float((df_f.get(COL_SEM_PREVISAO, pd.Series(1, index=df_f.index)) == 0).mean()) * 100,
            1,
        ),
        "dispersao_prevista": resumir_dispersao(df_f),
        "dispersao_prevista_vs_observada": concordancia,
        "horas_recentes_previsao": info_recentes,
        "n_features_modelo": len(features_modelo),
        "features_modelo": features_modelo,
        "python": sys.version.split()[0],
    }
    CLEANING_HISTORY_PATH.write_text(
        json.dumps(historico, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    resumo = historico["alvo_por_conjunto"]
    print(f"\nDataset: {DATASET_PATH} | Histórico: {CLEANING_HISTORY_PATH}")
    print(
        f"{len(df_f)} horas | {len(features_modelo)} atributos | limiar {limiar:.1f} MWmed | "
        f"horas calmas com início em 48h: treino {resumo['treino']['pct_inicio']}% / "
        f"teste {resumo['teste']['pct_inicio']}%"
    )
    print(f"Horas com previsão do tempo: {historico['horas_com_previsao_tempo_pct']}%")
    disp = historico["dispersao_prevista"]
    if disp.get("disponivel"):
        print(
            f"Dispersão prevista desfavorável: {disp['pct_desfavoravel']}% das horas com "
            f"previsão ({disp['pct_desfavoravel_em_periodo_critico']}% no período crítico)"
        )
    if concordancia.get("disponivel"):
        print(
            f"Índice previsto x observado (hora desfavorável): concordância "
            f"{concordancia['concordancia_pct']}%, sensibilidade "
            f"{concordancia['sensibilidade_pct']}%, precisão {concordancia['precisao_pct']}%"
        )
    print(
        f"Horas recentes para o app: {info_recentes['horas']} "
        f"({info_recentes['inicio']} a {info_recentes['fim']})"
    )


if __name__ == "__main__":
    executar_pipeline()

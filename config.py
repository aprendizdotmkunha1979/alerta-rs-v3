"""Configuração central do pipeline V3 (fonte única de parâmetros).

V3 — versão simplificada:
    * um único produto: alerta de INÍCIO de período crítico em até 48h, com índice de
      confiança (probabilidade calibrada + faixa baixa/média/alta);
    * um único cenário: dados do ONS com 48h de atraso (situação real dos dados abertos);
    * sem o plano de despacho do ONS (vetado pelos mentores);
    * atributos novos: previsão do tempo já emitida na hora t (Open-Meteo Previous Runs).

Não há variáveis de ambiente de cenário: para mudar algo, edite este arquivo.
"""

from pathlib import Path

# --- Diretórios -------------------------------------------------------------
RAW_DIR = Path("data/raw")
PROCESSED_DIR = Path("data/processed")
MODELS_DIR = Path("models")
ARTIFACTS_DIR = Path("artifacts")

MANIFEST_PATH = RAW_DIR / "ingestion_manifest.json"
DATASET_PATH = PROCESSED_DIR / "dataset_rs_alerta.csv"
HORAS_RECENTES_PATH = PROCESSED_DIR / "horas_recentes.csv"
CLEANING_HISTORY_PATH = PROCESSED_DIR / "cleaning_history.json"
MODELO_PATH = MODELS_DIR / "modelo_alerta.joblib"
METADADOS_PATH = MODELS_DIR / "alerta_metadata.json"

# --- Estágio 1: coleta ------------------------------------------------------
ONS_API_BASE = "https://dados.ons.org.br/api/3/action"
OPEN_METEO_ARCHIVE = "https://archive-api.open-meteo.com/v1/archive"
ANOS_DESEJADOS = ("2023", "2024", "2025", "2026")
DATA_INICIO = "2023-01-01"
FUSO = "America/Sao_Paulo"

DATASETS_ONS_ENERGIA = {
    "geracao_horaria": "geracao-usina-2",
    "carga_energia": "carga-energia",
    "cmo_semi_horario": "cmo-semi-horario",
}
DATASETS_ONS_HIDRO = {
    "ear_subsistema": "ear-diario-subsistema",
    "ena_subsistema": "ena-diario-subsistema",
}
POLOS_RS = {
    "candiota": {"lat": -31.5578, "lon": -53.6736},  # carvão
    "canoas": {"lat": -29.9178, "lon": -51.1836},  # gás/derivados
}
VARIAVEIS_CLIMA = (
    "temperature_2m",
    "relative_humidity_2m",
    "wind_speed_10m",
    "surface_pressure",
)

# --- Previsão do tempo já emitida (Open-Meteo Previous Runs API) -------------
# `<variavel>_previous_dayN` = valor previsto N x 24h antes da hora a que se refere.
# Arquivo das previsões: a partir de jan/2024 na maioria dos modelos; antes disso os
# atributos ficam vazios (NaN) e `previsao_sem_dado = 1`.
OPEN_METEO_PREVIOUS_RUNS = "https://previous-runs-api.open-meteo.com/v1/forecast"
INICIO_PREVISAO = "2024-01-01"
# Polos térmicos (temperatura/chuva) + polos eólicos (vento forte tende a reduzir o
# despacho térmico). Coordenadas aproximadas dos parques.
POLOS_PREVISAO = {
    "candiota": {**POLOS_RS["candiota"], "tipo": "termico"},
    "canoas": {**POLOS_RS["canoas"], "tipo": "termico"},
    "osorio": {"lat": -29.89, "lon": -50.27, "tipo": "eolico"},
    "santa_vitoria_do_palmar": {"lat": -33.52, "lon": -53.37, "tipo": "eolico"},
}
VARIAVEIS_PREVISAO = ("temperature_2m", "precipitation", "wind_speed_100m")
# Regra anti-vazamento: na hora t, a previsão para (t, t+24] vem da rodada de 2 dias
# antes (emitida até t-24h) e a de (t+24, t+48] da rodada de 3 dias antes (também até
# t-24h). A folga de 24h cobre o tempo de publicação de cada rodada.
OFFSETS_PREVISAO_DIAS = (2, 3)

# --- Harmonização e junção --------------------------------------------------
CODIGOS_SUBSISTEMA_SUL = {"S", "SUL"}
DEFASAGEM_SERIES_DIARIAS = 1  # dias (+1 => cada hora só vê o dia anterior fechado)
LIMITE_FFILL_HORARIO_H = 6  # ffill máximo em séries horárias (sem bfill)
LIMITE_FFILL_DIARIO_H = 72  # ffill máximo em séries diárias (Carga, EAR, ENA)
LIMITES_FFILL_POR_COLUNA_H = {"sul_cmo_r_mwh": 24}  # CMO muda devagar (ver histórico V2.3)

# Valores vazios por usina fóssil do RS (definem o alvo). Regra por usina:
#   lacuna <= LIMITE_FFILL_USINA_H                -> repete o último valor da usina
#   lacuna até LACUNA_LONGA_USINA_H, usina gerando -> hora fica NaN (falha de medição)
#   lacuna até LACUNA_LONGA_USINA_H, usina parada  -> 0
#   lacuna > LACUNA_LONGA_USINA_H                  -> 0 (fora de operação; listada no histórico)
LIMITE_FFILL_USINA_H = 6
LACUNA_LONGA_USINA_H = 168
GERACAO_DESLIGADA_MW = 1.0

# Atraso dos dados abertos do ONS: na hora t, geração/CMO/carga/EAR/ENA só até t - 48h.
# Clima observado e previsão do tempo não atrasam.
LATENCIA_H = 48

# --- Atributos causais ------------------------------------------------------
LAGS_H = (1, 3, 6, 24, 168)
COLUNAS_LAG = (
    "rs_termica_fossil_mw",
    "sul_eolica_mw",
    "sul_hidraulica_mw",
    "sul_cmo_r_mwh",
    "rs_temp_media_c",
    "rs_vento_medio_kmh",
)
JANELAS_MEDIA_H = (6, 24)
COLUNAS_MEDIA = ("rs_termica_fossil_mw", "sul_eolica_mw")

# Índice heurístico de condições desfavoráveis à dispersão (0 a 3)
VENTO_FRACO_KMH = 9.0
AMPLITUDE_ALTA_C = 10.0
JANELA_AMPLITUDE_H = 24
NOITE_INICIO_H = 20
NOITE_FIM_H = 8

# --- Alvo e divisão ---------------------------------------------------------
HORIZONTE_H = 48
PERCENTIL_ALVO = 0.75
LIMIAR_MINIMO_MW = 50.0
FRACAO_TREINO = 0.8
PURGA_H = 168  # isolamento treino/teste (>= horizonte; 168 = maior lag)
COL_TEMPO = "din_instante"

# Estado "dia crítico": média da geração fóssil do RS nas últimas 24h acima do limiar.
JANELA_ESTADO_H = 24
COL_ESTADO = "estado_critico_agora"  # 0 = calmo, 1 = crítico (o que a UBS sabe agora)
COL_ALVO = f"alvo_inicio_{HORIZONTE_H}h"  # calmo agora -> crítico em até 48h?

# Colunas do CSV que nunca entram como atributo do modelo
COLUNAS_FORA_DO_MODELO = {
    COL_TEMPO,
    "conjunto",
    COL_ESTADO,  # o modelo só vê horas calmas: o estado é constante
    COL_ALVO,
    "sul_termica_fossil_mw",  # contém a própria térmica do RS
    "sul_nuclear_mw",  # sempre zero no Sul
    "sul_ear_ear_max_subsistema",  # capacidade máxima: praticamente constante
}

# --- Treino -----------------------------------------------------------------
SEMENTE = 42
EXPERIMENTO_MLFLOW = "rs-alerta-inicio-48h"
MEIA_VIDA_PESO_DIAS = 365  # janela "ponderada": peso cai à metade a cada ano
N_DOBRAS_VALIDACAO = 6  # validação walk-forward (blocos de ~3 meses)
FRACAO_INICIAL_CV = 0.5  # as dobras cobrem só a metade final do treino
AGRUPAR_AVISOS_H = 12  # alertas a menos de 12h um do outro = um aviso para a UBS

# Calibração: transforma a saída do modelo em probabilidade observada.
# "isotonica" (flexível) ou "sigmoide" (mais estável com poucos eventos).
METODO_CALIBRACAO = "isotonica"

# Faixas do índice de confiança, sobre a probabilidade CALIBRADA (fixadas antes de ver
# o teste). A taxa de acerto de cada faixa é medida no teste e mostrada à UBS.
FAIXAS_CONFIANCA = (("baixa", 0.0), ("media", 0.30), ("alta", 0.60))

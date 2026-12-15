"""Teste de fumaça: roda features.py + train.py + a lógica do app em dados SINTÉTICOS.

Gera arquivos brutos com a mesma estrutura do ONS e do Open-Meteo em testes/tmp/,
num mundo artificial em que o vento previsto nos parques eólicos antecipa o início do
período crítico. Depois roda o pipeline e confere:
    1. que tudo executa de ponta a ponta;
    2. que não há vazamento na previsão do tempo (inclusive na dispersão prevista);
    3. que o Random Forest (comparação) encontra o sinal (Brier skill > 0,3) e usa a
       previsão de vento entre os atributos mais importantes;
    4. que o app consegue abrir models/modelo_alerta.joblib, prever as horas de teste e
       recentes e reproduzir o Brier que o train.py reportou;
    5. (14/12) que a camada de dispersão prevista existe, fica fora do modelo de
       despacho, e que o risco de concentração combina despacho × dispersão;
    6. (14/12) que a auditoria antiga ganha as colunas novas sem perder linhas;
    7. (14/12) que a página do celular (gerar_pwa.py) é gerada com a mesma previsão do app.

Os números NÃO dizem nada sobre os dados reais; servem para pegar erros de código.

    uv run python testes/teste_fumaca.py
"""

import json
import os
import runpy
import shutil
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
TMP = RAIZ / "testes" / "tmp"


def gerar_dados_sinteticos(raw: Path) -> None:
    rng = np.random.default_rng(0)
    t = pd.date_range("2023-01-01", "2025-12-31 23:00", freq="h")
    n = len(t)
    # Vento "verdadeiro" suave; o estado térmico fica alto quando o vento médio é fraco
    w = pd.Series(rng.normal(0, 1, n)).rolling(72, center=True, min_periods=1).mean().to_numpy()
    w = 25 + 60 * w
    viz = pd.Series(w).rolling(36, center=True, min_periods=1).mean().to_numpy()
    estado = (viz < np.quantile(viz, 0.3)).astype(float)
    fossil = 300 + 500 * estado + rng.normal(0, 60, n)

    def base(estado_uf: str, tipo: str, valor, usina: str) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "din_instante": t,
                "id_subsistema": "S",
                "id_estado": estado_uf,
                "nom_tipocombustivel": tipo,
                "val_geracao": valor,
                "nom_usina": usina,
            }
        )

    g = pd.concat(
        [
            base("RS", "Carvão", fossil * 0.6, "UTE CANDIOTA"),
            base("RS", "Gás", fossil * 0.4, "UTE CANOAS"),
            base("RS", "Eólica", np.clip(w * 20, 0, None), "EOL X"),
            base("PR", "Hidráulica", 5000 + rng.normal(0, 300, n), "UHE Y"),
        ]
    )
    g.loc[g.sample(frac=0.001, random_state=1).index, "val_geracao"] = np.nan
    (raw / "geracao_horaria").mkdir(parents=True)
    for ano, parte in g.groupby(g["din_instante"].dt.year):
        parte.to_csv(raw / f"geracao_horaria/GERACAO_USINA-2_{ano}.csv", sep=";", index=False)

    meia_hora = pd.date_range(t[0], t[-1] + pd.Timedelta(minutes=30), freq="30min")
    (raw / "cmo_semi_horario").mkdir()
    pd.DataFrame(
        {
            "din_instante": meia_hora,
            "id_subsistema": "S",
            "val_cmo": 200 + rng.normal(0, 30, len(meia_hora)),
        }
    ).to_csv(raw / "cmo_semi_horario/cmo.csv", sep=";", index=False)

    dias = pd.date_range(t[0], t[-1], freq="D")
    for pasta, col in (
        ("carga_energia", "val_cargaenergiamwmed"),
        ("ear_subsistema", "ear_verif_subsistema_mwmes"),
        ("ena_subsistema", "ena_bruta_regiao_mwmed"),
    ):
        (raw / pasta).mkdir()
        pd.DataFrame(
            {"din_instante": dias, "id_subsistema": "S", col: rng.normal(100, 10, len(dias))}
        ).to_csv(raw / f"{pasta}/serie.csv", sep=";", index=False)

    # Amplitude térmica diária variável (de ~6 a ~16 °C): o índice de dispersão varia
    ext = pd.date_range(t[0], t[-1] + pd.Timedelta(hours=48), freq="h")
    amp_dia = pd.Series(rng.uniform(3, 8, len(ext.normalize().unique())), ext.normalize().unique())
    amp = amp_dia.reindex(ext.normalize()).to_numpy()
    temp_ext = pd.Series(18 + amp * np.sin(np.arange(len(ext)) / 24 * 2 * np.pi), index=ext)
    # Vento de superfície: fraco (< 9 km/h) em parte das horas
    vento10_ext = pd.Series(
        np.clip(
            pd.Series(rng.normal(0, 1, len(ext))).rolling(24, min_periods=1).mean() * 25 + 11,
            0,
            None,
        ).to_numpy(),
        index=ext,
    )

    (raw / "clima_rs").mkdir()
    for polo in ("candiota", "canoas"):
        pd.DataFrame(
            {
                "time": t.strftime("%Y-%m-%dT%H:%M"),
                "temperature_2m": temp_ext.reindex(t).to_numpy() + rng.normal(0, 0.5, n),
                "relative_humidity_2m": 70.0,
                "wind_speed_10m": w / 5 + 10,
                "surface_pressure": 1013 + rng.normal(0, 2, n),
                "polo_rs": polo,
            }
        ).to_csv(raw / f"clima_rs/clima_horario_{polo}.csv", sep=";", index=False)

    # Previsões já emitidas: a partir de 2024 e até 2 dias depois do fim (como a API real).
    # Quanto mais antiga a rodada, mais erro.
    tp = pd.date_range("2024-01-01", t[-1] + pd.Timedelta(hours=48), freq="h")
    w_ext = pd.Series(
        np.concatenate([w, np.full(48, w[-1])]),
        index=pd.date_range(t[0], periods=n + 48, freq="h"),
    )
    wp = w_ext.reindex(tp).to_numpy()
    (raw / "previsao_clima_rs").mkdir()
    polos = (
        ("candiota", "termico"),
        ("canoas", "termico"),
        ("osorio", "eolico"),
        ("santa_vitoria_do_palmar", "eolico"),
    )
    for polo, tipo in polos:
        df = pd.DataFrame({"time": tp.strftime("%Y-%m-%dT%H:%M")})
        for nd in (2, 3):
            df[f"temperature_2m_previous_day{nd}"] = temp_ext.reindex(tp).to_numpy() + rng.normal(
                0, 0.7 * nd, len(tp)
            )
            df[f"precipitation_previous_day{nd}"] = np.clip(rng.normal(0, 0.3, len(tp)), 0, None)
            df[f"wind_speed_100m_previous_day{nd}"] = wp + rng.normal(0, 5 * nd, len(tp))
            df[f"wind_speed_10m_previous_day{nd}"] = np.clip(
                vento10_ext.reindex(tp).to_numpy() + rng.normal(0, nd, len(tp)), 0, None
            )
        df["polo"], df["tipo_polo"] = polo, tipo
        df.to_csv(raw / f"previsao_clima_rs/previsao_{polo}.csv", sep=";", index=False)


def conferir_app() -> pd.DataFrame:
    """O app abre o joblib, prevê teste + horas recentes e reproduz o Brier do treino."""
    from app_logica import (
        carregar_horas,
        carregar_modelo,
        conferir_com_metadados,
        montar_linha_do_tempo,
        texto_acerto_faixa,
        texto_dispersao,
    )
    from config import CLEANING_HISTORY_PATH, DATASET_PATH, HORAS_RECENTES_PATH, MODELO_PATH

    pacote = carregar_modelo(MODELO_PATH)
    dataset, recentes = carregar_horas(DATASET_PATH, HORAS_RECENTES_PATH)
    linha = montar_linha_do_tempo(pacote, dataset, recentes)
    metadados = json.loads(Path("models/alerta_metadata.json").read_text(encoding="utf-8"))
    historico = json.loads(CLEANING_HISTORY_PATH.read_text(encoding="utf-8"))
    problemas = conferir_com_metadados(linha, pacote, metadados, historico)
    assert not problemas, f"app diverge do treino: {problemas}"
    assert linha["recente"].any(), "sem horas recentes: a previsão atual ficaria vazia"
    calmas = linha[linha["estado_critico"] == 0]
    assert calmas["prob"].between(0, 1).all() and calmas["faixa"].ne("").all()
    assert linha.loc[linha["estado_critico"] == 1, "prob"].isna().all()
    ultima = linha.iloc[-1]
    print(
        f"App: {len(linha)} horas ({linha['recente'].sum()} recentes), "
        f"{linha['alerta'].mean():.0%} com alerta | última hora {ultima['din_instante']}: "
        f"{ultima['nivel']}, risco {ultima['exposicao']}, dispersão {ultima['dispersao']}"
    )
    if ultima["faixa"]:
        print("     " + texto_acerto_faixa(pacote, ultima["faixa"]).replace("**", ""))
    print("     " + texto_dispersao(ultima).replace("**", ""))
    return linha


def conferir_exposicao(linha: pd.DataFrame) -> None:
    """Risco de concentração = despacho × dispersão, nas três combinações."""
    from app_logica import classificar_dispersao, nivel_exposicao
    from config import HORAS_DESFAVORAVEIS_ALERTA

    # Regra isolada
    h = HORAS_DESFAVORAVEIS_ALERTA
    disp = classificar_dispersao(
        pd.Series([h, 0, np.nan, np.nan, 0]), pd.Series([0, 0, h, np.nan, np.nan])
    )
    assert list(disp) == [
        "desfavoravel",
        "favoravel",
        "desfavoravel",
        "sem_previsao",
        "sem_previsao",
    ], list(disp)
    exp = nivel_exposicao(
        pd.Series(["critico", "alerta", "alerta", "normal", "critico"]),
        pd.Series(["desfavoravel", "favoravel", "sem_previsao", "desfavoravel", "favoravel"]),
    )
    assert list(exp) == ["alta", "moderada", "moderada", "baixa", "moderada"], list(exp)

    # Na linha do tempo do app
    assert set(linha["exposicao"]) <= {"alta", "moderada", "baixa"}
    emitindo = linha["nivel"].isin(["critico", "alerta"])
    assert (linha.loc[~emitindo, "exposicao"] == "baixa").all()
    alta = linha["exposicao"] == "alta"
    assert (emitindo[alta]).all() and (linha.loc[alta, "dispersao"] == "desfavoravel").all()
    assert alta.any(), "nenhuma hora de risco alto no mundo sintético"
    contagem = linha["exposicao"].value_counts(normalize=True).round(2).to_dict()
    print(f"Risco de concentração nas horas do app: {contagem}")


def conferir_dispersao_no_dataset(metadados_hist: dict) -> None:
    from config import COLUNAS_DISPERSAO_PREVISTA

    dataset = pd.read_csv("data/processed/dataset_rs_alerta.csv", parse_dates=["din_instante"])
    for col in COLUNAS_DISPERSAO_PREVISTA:
        assert col in dataset, f"{col} fora do dataset"
        assert col not in metadados_hist["features_modelo"], f"{col} virou atributo do modelo"
    com_prev = dataset["din_instante"] >= "2024-01-03"
    horas = dataset.loc[com_prev, "disp_prev_horas_0a24h"]
    assert horas.notna().mean() > 0.95 and horas.between(0, 24).all()
    assert dataset.loc[~com_prev, "disp_prev_horas_0a24h"].isna().mean() > 0.95
    conc = metadados_hist["dispersao_prevista_vs_observada"]
    assert conc["disponivel"] and conc["horas_comparadas"] > 1000, conc
    print(
        f"Dispersão prevista no dataset: ok | concordância com o observado "
        f"{conc['concordancia_pct']}% (sensibilidade {conc['sensibilidade_pct']}%)"
    )


def conferir_auditoria_migrada() -> None:
    """Um previsoes.csv com as colunas de até 11/12 ganha as novas sem perder linhas."""
    import tempfile

    from app_logica import COLUNAS_AUDITORIA, COLUNAS_AUDITORIA_ATE_11_12, registrar_previsao

    with tempfile.TemporaryDirectory() as pasta:
        caminho = Path(pasta) / "previsoes.csv"
        antiga = {c: f"x_{c}" for c in COLUNAS_AUDITORIA_ATE_11_12}
        pd.DataFrame([antiga]).to_csv(caminho, index=False)
        novo = {c: f"y_{c}" for c in COLUNAS_AUDITORIA}
        assert registrar_previsao(novo, caminho)
        lido = pd.read_csv(caminho, dtype=str, keep_default_na=False)
        assert list(lido.columns) == COLUNAS_AUDITORIA and len(lido) == 2
        assert lido.iloc[0]["hora_dados"] == "x_hora_dados" and lido.iloc[0]["exposicao"] == ""
        assert lido.iloc[1]["exposicao"] == "y_exposicao"
        assert not registrar_previsao(novo, caminho), "registro repetido entrou de novo"
    print("Auditoria: arquivo antigo migrado sem perder linhas: ok")


def conferir_pagina_celular(linha: pd.DataFrame) -> None:
    """A página do celular sai completa e diz o mesmo que o app na hora mais recente."""
    import tempfile

    import gerar_pwa
    from app_logica import carregar_modelo, termos_equacao
    from config import MODELO_PATH

    pacote = carregar_modelo(MODELO_PATH)
    with tempfile.TemporaryDirectory() as pasta:
        caminho = gerar_pwa.gerar(linha, pacote, "0" * 16, Path(pasta))
        arquivos = {a.name for a in Path(pasta).iterdir()}
        esperados = {"index.html", "sw.js", "manifest.webmanifest", "previsao.json"}
        assert esperados | {"icone-192.png", "icone-512.png", "icone-apple.png"} <= arquivos
        previsao = json.loads(caminho.read_text(encoding="utf-8"))
    ultima = linha.iloc[-1]
    assert previsao["risco"] == ultima["exposicao"]
    assert previsao["termos"] == termos_equacao(ultima, float(pacote["limiar_mw"]))
    assert 0 < len(previsao["historico"]) <= gerar_pwa.HORAS_HISTORICO
    assert pd.Timestamp(previsao["valida_ate"]) > pd.Timestamp(previsao["hora_dados"])
    print(f"Página do celular: ok ({previsao['termos']['risco']['valor']})")


def conferir_regra_como_produto() -> None:
    """O caminho em que o produto é a regra (como nos dados reais de 11/12) também funciona:
    o joblib abre a RegraProximidade e o app prevê com ela."""
    import tempfile

    from app_logica import carregar_horas, prever
    from calibracao import Calibrador, RegraProximidade
    from config import COL_ALVO, COL_ESTADO, DATASET_PATH, HORAS_RECENTES_PATH

    dataset, recentes = carregar_horas(DATASET_PATH, HORAS_RECENTES_PATH)
    coluna = "candiota_termica_mw_media_24h"
    treino = dataset[(dataset["conjunto"] == "treino") & (dataset[COL_ESTADO] == 0)]
    regra = RegraProximidade(coluna)
    pacote = {
        "modelo": regra,
        "calibrador": Calibrador().fit(regra.escore(treino), treino[COL_ALVO]),
        "features": [coluna],
        "limiar_aviso": 0.5,
        "faixas": [
            {"faixa": "baixa", "prob_minima": 0.0},
            {"faixa": "media", "prob_minima": 0.3},
            {"faixa": "alta", "prob_minima": 0.6},
        ],
    }
    with tempfile.NamedTemporaryFile(suffix=".joblib") as arq:
        joblib.dump(pacote, arq.name)
        pacote = joblib.load(arq.name)
    saida = prever(pacote, recentes)
    calmas = recentes[COL_ESTADO] == 0
    assert saida.loc[calmas, "prob"].between(0, 1).all(), "regra como produto não prevê"
    print(f"Regra como produto: ok ({int(calmas.sum())} horas recentes calmas previstas)")


def main() -> None:
    shutil.rmtree(TMP, ignore_errors=True)
    gerar_dados_sinteticos(TMP / "data" / "raw")
    os.chdir(TMP)  # os caminhos do config.py são relativos: tudo é gravado em testes/tmp
    sys.path.insert(0, str(RAIZ))

    import features
    import train

    print("\n### features.py ###")
    features.executar_pipeline()
    print("\n### teste_vazamento_previsao.py ###")
    runpy.run_path(str(RAIZ / "teste_vazamento_previsao.py"))
    print("\n### train.py ###")
    train.executar()

    metadados = json.loads(Path("models/alerta_metadata.json").read_text(encoding="utf-8"))
    from config import ATRIBUTOS_ENXUTOS, PRODUTO_FIXO

    # O pipeline encontra o sinal sintético (vento previsto) no Random Forest com todos os
    # atributos. O produto é o PRODUTO_FIXO ou, sem ele, o de menor Brier na validação.
    comparativo = pd.read_csv("artifacts/comparativo.csv").set_index("combinacao")
    skill = comparativo.loc["random_forest__completo", "teste_brier_skill"]
    assert skill > 0.3, f"Random Forest não encontrou o sinal sintético (skill {skill:.2f})"
    menor_brier = comparativo["cv_brier"].idxmin()
    assert metadados["menor_cv_brier_nome"] == menor_brier
    esperado = PRODUTO_FIXO or menor_brier
    assert metadados["selecionado"] == esperado, (metadados["selecionado"], esperado)
    enxuta = pd.read_csv("artifacts/coeficientes_logistica_enxuta__completo.csv")["atributo"]
    assert len(enxuta) <= len(ATRIBUTOS_ENXUTOS) + 1, list(enxuta)
    assert set(enxuta) - set(ATRIBUTOS_ENXUTOS) <= {c for c in enxuta if c.startswith("sul_ena_")}
    conferir_regra_como_produto()
    importancias = pd.read_csv(
        "artifacts/importancias_random_forest__completo.csv", index_col="atributo"
    )
    top10 = list(importancias.index[:10])
    assert any(a.startswith("prev_vento100") for a in top10), f"previsão fora do top 10: {top10}"
    assert not any(a.startswith("disp_prev_") for a in importancias.index), "dispersão no RF"
    # Eventos do teste contados pelo estado REAL: cada um vem LATENCIA_H antes do mesmo
    # evento visto pelo estado conhecido. E o estado real nunca pode virar atributo.
    from config import CLEANING_HISTORY_PATH, COL_ESTADO, LATENCIA_H

    dataset = pd.read_csv("data/processed/dataset_rs_alerta.csv", parse_dates=["din_instante"])
    teste_df = dataset[dataset["conjunto"] == "teste"]
    reais = train.eventos_de_inicio(teste_df)
    conhecidos = train.eventos_de_inicio(teste_df, COL_ESTADO)
    assert metadados["teste"]["eventos"] == len(reais) > 0, "train.py não usa o estado real"
    atraso = pd.Series(conhecidos[: len(reais)] - reais[: len(conhecidos)]).median()
    assert atraso == pd.Timedelta(hours=LATENCIA_H), f"eventos reais deslocados {atraso}"
    assert "estado_critico_real" not in importancias.index, "estado real virou atributo"

    print("\n### camada de dispersão ###")
    conferir_dispersao_no_dataset(json.loads(CLEANING_HISTORY_PATH.read_text(encoding="utf-8")))

    print("\n### app (models/modelo_alerta.joblib) ###")
    linha = conferir_app()
    conferir_exposicao(linha)
    conferir_auditoria_migrada()
    conferir_pagina_celular(linha)
    print(
        f"\nTESTE DE FUMAÇA OK — RF skill {skill:.2f}; vento no top 10; produto "
        f"{metadados['selecionado']}, menor Brier {menor_brier}; regra como produto ok; "
        "dispersão prevista fora do modelo e sem vazamento; risco de concentração ok; app ok; "
        "página do celular ok."
    )


if __name__ == "__main__":
    main()

"""Teste de fumaça: roda features.py + train.py em dados SINTÉTICOS, sem internet.

Gera arquivos brutos com a mesma estrutura do ONS e do Open-Meteo em testes/tmp/,
num mundo artificial em que o vento previsto nos parques eólicos antecipa o início do
período crítico. Depois roda o pipeline e confere:
    1. que tudo executa de ponta a ponta;
    2. que não há vazamento na previsão do tempo;
    3. que o Random Forest calibrado encontra o sinal (Brier skill > 0,3) e usa a
       previsão de vento entre os atributos mais importantes.

Os números NÃO dizem nada sobre os dados reais; servem para pegar erros de código.

    uv run python testes/teste_fumaca.py
"""

import os
import runpy
import shutil
import sys
from pathlib import Path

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

    (raw / "clima_rs").mkdir()
    for polo in ("candiota", "canoas"):
        pd.DataFrame(
            {
                "time": t.strftime("%Y-%m-%dT%H:%M"),
                "temperature_2m": 18
                + 8 * np.sin(np.arange(n) / 24 * 2 * np.pi)
                + rng.normal(0, 1, n),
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
        ("svp", "eolico"),
    )
    for polo, tipo in polos:
        df = pd.DataFrame({"time": tp.strftime("%Y-%m-%dT%H:%M")})
        for nd in (2, 3):
            df[f"temperature_2m_previous_day{nd}"] = 18 + rng.normal(0, 2, len(tp))
            df[f"precipitation_previous_day{nd}"] = np.clip(rng.normal(0, 0.3, len(tp)), 0, None)
            df[f"wind_speed_100m_previous_day{nd}"] = wp + rng.normal(0, 5 * nd, len(tp))
        df["polo"], df["tipo_polo"] = polo, tipo
        df.to_csv(raw / f"previsao_clima_rs/previsao_{polo}.csv", sep=";", index=False)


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

    import json

    metadados = json.loads(Path("models/alerta_metadata.json").read_text(encoding="utf-8"))
    skill = metadados["teste"]["brier_skill"]
    assert skill > 0.3, f"Random Forest não encontrou o sinal sintético (skill {skill:.2f})"
    importancias = pd.read_csv(
        f"artifacts/importancias_{metadados['selecionado']}.csv", index_col="atributo"
    )
    top10 = list(importancias.index[:10])
    assert any(a.startswith("prev_vento100") for a in top10), f"previsão fora do top 10: {top10}"
    print(f"\nTESTE DE FUMAÇA OK — Brier skill {skill:.2f}; previsão de vento no top 10.")


if __name__ == "__main__":
    main()

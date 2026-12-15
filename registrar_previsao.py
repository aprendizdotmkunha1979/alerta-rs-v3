"""Confere o modelo com os dados e registra a previsão atual na auditoria (V3).

Substitui o preparar_app.py da V2.4: o app agora lê models/modelo_alerta.joblib direto e
não precisa de app_data/. Este script só faz o que não deve depender de alguém abrir o app:

    1. aplica o modelo ao teste e confere com models/alerta_metadata.json (mesmo Brier,
       mesmo limiar, mesmo modelo). Se não bater, o dataset e o modelo são de execuções
       diferentes: para e diz o que rodar;
    2. registra a previsão da hora mais recente em auditoria/previsoes.csv, ANTES de o
       resultado existir (o commit diário desse arquivo é a prova). Desde 14/12 o registro
       inclui o risco de concentração de poluentes e a dispersão prevista;
    3. gera a página do celular das UBSs em site/ (gerar_pwa.py), com a mesma previsão.

Se a hora mais recente tiver mais de IDADE_MAXIMA_PREVISAO_H, para sem registrar.

Rotina diária (coleta, features, treino e este script, nessa ordem):
    uv run python rotina_diaria.py
    git add auditoria/previsoes.csv site/
    git commit -m "auditoria: previsão de $(date +%d/%m)" && git push   # publica a página
"""

import argparse
import hashlib
from datetime import datetime

import pandas as pd

import gerar_pwa
from app_logica import (
    ARQ_MODELO,
    AUDITORIA_PATH,
    carregar_historico,
    carregar_horas,
    carregar_metadados,
    carregar_modelo,
    conferir_arquivos,
    conferir_com_metadados,
    montar_linha_do_tempo,
    registrar_previsao,
)
from config import IDADE_MAXIMA_PREVISAO_H


def sha_modelo() -> str:
    return hashlib.sha256(ARQ_MODELO.read_bytes()).hexdigest()[:16]


def _horas(valor) -> int | None:
    return None if pd.isna(valor) else int(valor)


def executar(forcar: bool = False) -> None:
    conferir_arquivos()
    pacote = carregar_modelo()
    dataset, recentes = carregar_horas()
    linha = montar_linha_do_tempo(pacote, dataset, recentes)

    problemas = conferir_com_metadados(linha, pacote, carregar_metadados(), carregar_historico())
    if problemas:
        print("Modelo e dados NÃO batem com o treino:")
        for p in problemas:
            print(f"  - {p}")
        if not forcar:
            msg = "Rode de novo `features.py` e `train.py` (ou use --forcar)."
            raise SystemExit(msg)
    else:
        print(f"Conferência com alerta_metadata.json: ok ({pacote['nome']})")

    ultima = linha.iloc[-1]
    if not ultima["recente"]:
        print("[Aviso] Não há horas recentes (horas_recentes.csv): nada a registrar.")
        return
    latencia = int(pacote["latencia_dados_ons_h"])
    t = ultima["din_instante"]
    # Vale mesmo com --forcar: previsão de janela que já está passando não é prova de nada.
    idade_h = (pd.Timestamp.now() - t).total_seconds() / 3600
    if idade_h > IDADE_MAXIMA_PREVISAO_H:
        msg = (
            f"A hora mais recente ({t:%d/%m/%Y %Hh}) tem {idade_h:.0f}h, mais que o máximo de "
            f"{IDADE_MAXIMA_PREVISAO_H}h: previsão NÃO registrada. Atualize a coleta."
        )
        raise SystemExit(msg)
    calma = ultima["estado_critico"] == 0
    registro = {
        "feita_em": datetime.now().isoformat(timespec="seconds"),
        "hora_dados": str(t),
        "ultimo_dado_ons": str(t - pd.Timedelta(hours=latencia)),
        "valida_ate": str(t + pd.Timedelta(hours=int(pacote["horizonte_h"]))),
        "latencia_ons_h": latencia,
        "nivel": ultima["nivel"],
        "alerta": bool(ultima["alerta"]),
        "probabilidade": round(float(ultima["prob"]), 4) if calma else None,
        "faixa": ultima["faixa"] or None,
        "limiar_aviso": round(float(pacote["limiar_aviso"]), 4),
        "estado_conhecido": int(ultima["estado_critico"]),
        "previsao_tempo": bool(ultima["previsao_tempo"]),
        "modelo": pacote["nome"],
        "modelo_sha": sha_modelo(),
        "exposicao": ultima["exposicao"],
        "dispersao": ultima["dispersao"],
        "horas_desfavoraveis_0a24h": _horas(ultima["disp_horas_0a24h"]),
        "horas_desfavoraveis_24a48h": _horas(ultima["disp_horas_24a48h"]),
    }
    novo = registrar_previsao(registro)
    print(
        f"Previsão de {t:%d/%m/%Y %Hh} (válida até {registro['valida_ate'][:16]}): "
        f"risco de concentração {registro['exposicao']} | despacho {registro['nivel']}"
        + (
            f", probabilidade {registro['probabilidade']:.2f} ({registro['faixa']})"
            if calma
            else ""
        )
        + f" | dispersão {registro['dispersao']}"
    )
    print(f"Auditoria: {'registrada' if novo else 'já estava registrada'} em {AUDITORIA_PATH}")
    pagina = gerar_pwa.gerar(linha, pacote, registro["modelo_sha"])
    print(f"Página do celular atualizada: {pagina.parent}/ (publique com git push)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--forcar",
        action="store_true",
        help="registra mesmo se o modelo não bater com os metadados do treino",
    )
    executar(ap.parse_args().forcar)

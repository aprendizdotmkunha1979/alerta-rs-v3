"""Rotina diária: coleta, features, treino e registro da previsão, numa ordem só (V3).

    uv run python rotina_diaria.py

Para na primeira etapa que falhar. Depois do features.py confere a idade da hora mais
recente: se passar de IDADE_MAXIMA_PREVISAO_H, para antes do treino e não registra nada,
porque a janela de 48h já estaria passando. O commit fica com a pessoa: é o horário dele
no GitHub que prova que a previsão veio antes do resultado.
"""

import json
import subprocess
import sys
from pathlib import Path

import pandas as pd

from config import CLEANING_HISTORY_PATH, IDADE_MAXIMA_PREVISAO_H

RAIZ = Path(__file__).resolve().parent
COLETA = ("ingest.py", "ingest_clima_hidro.py", "ingest_previsao.py", "features.py")
PREVISAO = ("train.py", "registrar_previsao.py")


def rodar(script: str) -> None:
    print(f"\n=== {script} ===", flush=True)
    codigo = subprocess.run([sys.executable, script], cwd=RAIZ, check=False).returncode
    if codigo:
        raise SystemExit(f"\nParou em {script} (código {codigo}). Nada depois dele foi executado.")


def conferir_idade(historico: dict, agora: pd.Timestamp) -> None:
    """Para se a hora mais recente prevista for velha demais."""
    fim = historico["horas_recentes_previsao"]["fim"]
    print(
        f"\nGeração do ONS até {historico['fim_geracao_ons']} | clima até "
        f"{historico['fim_clima']} | hora mais recente para prever: {fim}"
    )
    if fim is None:
        raise SystemExit("Não há horas recentes: nada a registrar.")
    idade = (agora - pd.Timestamp(fim)).total_seconds() / 3600
    if idade > IDADE_MAXIMA_PREVISAO_H:
        raise SystemExit(
            f"A hora mais recente tem {idade:.0f}h (máximo {IDADE_MAXIMA_PREVISAO_H}h): previsão "
            "NÃO registrada. Veja qual fonte acima está parada. Se for o ONS, confira no portal "
            "se o arquivo do mês foi atualizado; se foi, apague o arquivo local e rode de novo."
        )
    print(f"Idade da previsão: {idade:.0f}h (ok)")


def main() -> None:
    for script in COLETA:
        rodar(script)
    historico = json.loads((RAIZ / CLEANING_HISTORY_PATH).read_text(encoding="utf-8"))
    conferir_idade(historico, pd.Timestamp.now())
    for script in PREVISAO:
        rodar(script)
    print(
        "\nPronto. Agora grave a prova no Git:\n"
        "  git add auditoria/previsoes.csv\n"
        f'  git commit -m "Auditoria: previsão de {pd.Timestamp.now():%d/%m}"\n'
        "  git push"
    )


if __name__ == "__main__":
    main()

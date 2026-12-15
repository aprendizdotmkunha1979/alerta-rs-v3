"""Baixa os dados horários do MonitorAr (MMA) e separa só as estações de Candiota.

    uv run python ingest_so2.py

Saída: data/externo/candiota_monitorar.csv, com todas as colunas originais como texto.
Nada é filtrado por código de validação nem convertido: o dicionário do MMA não informa fuso,
unidade nem o significado dos códigos, e isso se decide olhando os dados. O resumo impresso
mostra o que veio de cada estação.

Se o download falhar, baixe o .zip no navegador e ponha em data/externo/monitorar/.
Fonte: https://dados.mma.gov.br/dataset/ar-puro-monitorar (Creative Commons Atribuição).
"""

import io
import zipfile
from pathlib import Path

import pandas as pd

from ingest import baixar_arquivo

BASE = "https://dados.mma.gov.br/dataset/5be05b46-3bda-4f6e-9bf2-810e716fff33/resource"
ARQUIVOS = {  # a camada de dispersão só existe a partir de 2024
    "dados_monitorar_2024.zip": "b24d6cfa-4465-4124-a6c4-ec96ff7b7f9f",
    "dados_monitorar_2025.zip": "e4f35322-b8a7-423c-bc12-21bbd0804a0a",
}
PASTA = Path("data/externo/monitorar")
SAIDA = Path("data/externo/candiota_monitorar.csv")
MUNICIPIO = "CANDIOTA"
LINHAS_POR_BLOCO = 200_000


def formato(zf: zipfile.ZipFile, nome: str) -> tuple[str, str]:
    """Codificação e separador, vistos no começo do arquivo."""
    with zf.open(nome) as arquivo:
        inicio = arquivo.read(5_000_000)
    inicio = inicio[: inicio.rfind(b"\n") + 1] or inicio
    try:
        inicio.decode("utf-8")
        codificacao = "utf-8-sig"
    except UnicodeDecodeError:
        codificacao = "latin-1"
    cabecalho = inicio.split(b"\n", 1)[0]
    separador = max(";,\t|", key=lambda s: cabecalho.count(s.encode()))
    return codificacao, separador


def linhas_de_candiota(caminho: Path) -> pd.DataFrame:
    """Lê em blocos (o CSV aberto passa de 1 GB) e guarda só Candiota."""
    partes = []
    with zipfile.ZipFile(caminho) as zf:
        for nome in (n for n in zf.namelist() if n.lower().endswith(".csv")):
            codificacao, separador = formato(zf, nome)
            with zf.open(nome) as bruto:
                texto = io.TextIOWrapper(bruto, encoding=codificacao, newline="")
                blocos = pd.read_csv(texto, sep=separador, dtype=str, chunksize=LINHAS_POR_BLOCO)
                for bloco in blocos:
                    bloco.columns = bloco.columns.str.strip().str.lower()
                    local = bloco["no_municipio"].fillna("") + "|" + bloco["no_estacao"].fillna("")
                    partes.append(bloco[local.str.upper().str.contains(MUNICIPIO)])
    return pd.concat(partes, ignore_index=True) if partes else pd.DataFrame()


def executar() -> None:
    partes = []
    for nome, recurso in ARQUIVOS.items():
        destino = PASTA / nome
        if not destino.exists():
            print(f"Baixando {nome}...", flush=True)
            baixar_arquivo(f"{BASE}/{recurso}/download/{nome}", destino)
        parte = linhas_de_candiota(destino)
        print(f"{nome}: {len(parte)} linhas de Candiota", flush=True)
        partes.append(parte)
    dados = pd.concat(partes, ignore_index=True)
    if dados.empty:
        raise SystemExit("O MonitorAr não tem nenhuma linha de Candiota em 2024 e 2025.")
    dados.to_csv(SAIDA, sep=";", index=False)

    print("\nPor estação e poluente:")
    resumo = dados.groupby(["no_estacao", "cd_normalizado"], dropna=False).agg(
        linhas=("dh_medicao", "size"),
        com_valor=("nu_concentracao", "count"),
        inicio=("dh_medicao", "min"),
        fim=("dh_medicao", "max"),
    )
    print(resumo.to_string())
    print("\nCódigos de validação:")
    print(dados.value_counts(["st_situacao", "cd_flag", "ds_flag"], dropna=False).to_string())
    print(f"\nSalvo em {SAIDA} ({SAIDA.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    executar()

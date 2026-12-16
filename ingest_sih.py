"""Baixa as internações do SUS (SIH-SUS, arquivos RD do RS) e grava só totais por dia.

    uv run --with datasus-dbc python ingest_sih.py

Saída: data/raw/sih/internacoes_diarias.csv, uma linha por dia, sem nenhum registro individual.
LGPD: os arquivos RD não têm nome, mas têm uma linha por internação. Eles ficam numa pasta
temporária, são somados e apagados. Não versionar a saída: municípios pequenos têm dias com uma
única internação.

Municípios, doenças e faixas etárias estão fixados no PROTOCOLO_SAUDE.md. Mudar algo aqui depois
de rodar o validar_saude.py invalida o protocolo.

Se o FTP estiver bloqueado na rede, baixe os arquivos RDRSaamm.dbc por outra rede e informe a
pasta: python ingest_sih.py --pasta CAMINHO (apague a pasta depois).
"""

import argparse
import ftplib
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from config import RAW_DIR
from ingest import atualizar_manifesto, sha256

FTP_HOST = "ftp.datasus.gov.br"
FTP_PASTA = "/dissemin/publicos/SIHSUS/200801_/Dados"
IBGE_RS = "https://servicodados.ibge.gov.br/api/v1/localidades/estados/43/municipios"
SAIDA = RAW_DIR / "sih" / "internacoes_diarias.csv"

# Município de RESIDÊNCIA (código IBGE sem o dígito verificador, como no SIH)
MUNICIPIOS = {
    "430003": "Aceguá",
    "430160": "Bagé",
    "430435": "Candiota",
    "430965": "Hulha Negra",
    "431417": "Pedras Altas",
    "431450": "Pinheiro Machado",
}
BAGE = "430160"
CID_RESPIRATORIO = "J"  # CID-10, capítulo X
CID_CONTROLE = "S"  # lesões (fraturas, traumatismos): não deveriam mudar com a poluição

PRIMEIRA_COMPETENCIA = "2401"  # a dispersão prevista só existe a partir de 2024
# O arquivo segue o mês de processamento: uma internação pode aparecer meses depois.
MESES_FOLGA = 3
COLUNAS = ("N_AIH", "IDENT", "MUNIC_RES", "DT_INTER", "DIAG_PRINC", "COD_IDADE", "IDADE")
AIH_CONTINUACAO = "5"  # longa permanência: continuação, não é internação nova


def conferir_municipios() -> None:
    """Para se algum código não corresponder ao nome no IBGE."""
    resposta = requests.get(IBGE_RS, timeout=30)
    resposta.raise_for_status()
    ibge = {str(m["id"])[:6]: m["nome"] for m in resposta.json()}
    errados = {c: (n, ibge.get(c)) for c, n in MUNICIPIOS.items() if ibge.get(c) != n}
    if errados:
        raise SystemExit(f"Códigos que não batem com o IBGE (esperado, encontrado): {errados}")


def competencias_completas(nomes: list[str]) -> list[str]:
    """Competências (aamm) a partir de PRIMEIRA_COMPETENCIA; para se faltar um mês no meio."""
    achadas = {Path(n).stem.upper()[4:8] for n in nomes if Path(n).name.upper().startswith("RDRS")}
    achadas = sorted(c for c in achadas if c.isdigit() and c >= PRIMEIRA_COMPETENCIA)
    if not achadas:
        raise SystemExit("Nenhum arquivo RDRSaamm.dbc encontrado.")
    meses = pd.period_range(_periodo(PRIMEIRA_COMPETENCIA), _periodo(achadas[-1]), freq="M")
    faltando = sorted({m.strftime("%y%m") for m in meses} - set(achadas))
    if faltando:
        raise SystemExit(f"Faltam competências no meio do período: {faltando}")
    return achadas


def _periodo(competencia: str) -> pd.Period:
    return pd.Period(f"20{competencia[:2]}-{competencia[2:]}", freq="M")


def baixar(ftp_nome: str, destino: Path, tentativas: int = 3) -> None:
    for tentativa in range(1, tentativas + 1):
        try:
            with ftplib.FTP(FTP_HOST, timeout=120) as ftp, destino.open("wb") as arquivo:
                ftp.login()
                ftp.retrbinary(f"RETR {FTP_PASTA}/{ftp_nome}", arquivo.write)
            return
        except ftplib.all_errors as erro:
            if tentativa == tentativas:
                raise
            print(f"    [Aviso] Falha ({erro}). Nova tentativa ({tentativa}/{tentativas})")
            time.sleep(5 * tentativa)


def ler_dbf(caminho: Path, colunas: tuple[str, ...] = COLUNAS) -> pd.DataFrame:
    """Lê só as colunas pedidas de um DBF, como texto (formato de largura fixa)."""
    dados = caminho.read_bytes()
    n_linhas = int.from_bytes(dados[4:8], "little")
    inicio, tamanho = (int.from_bytes(dados[i : i + 2], "little") for i in (8, 10))
    campos, desloc = {}, 1  # o primeiro byte de cada linha marca registro apagado
    for i in range(32, inicio - 1, 32):
        if dados[i] == 0x0D:
            break
        nome = dados[i : i + 11].split(b"\0")[0].decode("ascii").upper()
        campos[nome] = (desloc, dados[i + 16])
        desloc += dados[i + 16]
    faltando = set(colunas) - set(campos)
    if faltando:
        raise ValueError(f"{caminho.name} não tem as colunas {sorted(faltando)}")
    if len(dados) < inicio + n_linhas * tamanho:
        raise ValueError(f"{caminho.name} está incompleto")
    tipo = np.dtype(
        {
            "names": ["APAGADO", *colunas],
            "formats": ["S1", *(f"S{campos[c][1]}" for c in colunas)],
            "offsets": [0, *(campos[c][0] for c in colunas)],
            "itemsize": tamanho,
        }
    )
    linhas = np.frombuffer(dados, dtype=tipo, count=n_linhas, offset=inicio)
    linhas = linhas[linhas["APAGADO"] != b"*"]
    return pd.DataFrame({c: np.char.strip(np.char.decode(linhas[c], "latin-1")) for c in colunas})


def ler_dbc(caminho: Path) -> pd.DataFrame:
    try:
        import datasus_dbc
    except ImportError as erro:
        raise SystemExit("Rode com: uv run --with datasus-dbc python ingest_sih.py") from erro
    dbf = caminho.with_suffix(".dbf")
    datasus_dbc.decompress(str(caminho), str(dbf))
    try:
        return ler_dbf(dbf)
    finally:
        dbf.unlink(missing_ok=True)


def filtrar(rd: pd.DataFrame) -> pd.DataFrame:
    """Internações novas dos municípios, com doença respiratória ou do grupo de controle."""
    cid = rd["DIAG_PRINC"].str.upper().str[:1]
    filtro = (
        rd["MUNIC_RES"].str[:6].isin(MUNICIPIOS)
        & (rd["IDENT"] != AIH_CONTINUACAO)
        & cid.isin([CID_RESPIRATORIO, CID_CONTROLE])
    )
    rd, cid = rd[filtro], cid[filtro]
    # COD_IDADE: 2 = dias, 3 = meses, 4 = anos, 5 = mais de 100 anos
    idade = pd.to_numeric(rd["IDADE"], errors="coerce")
    unidade = rd["COD_IDADE"]
    return pd.DataFrame(
        {
            "aih": rd["N_AIH"],
            "dia": pd.to_datetime(rd["DT_INTER"], format="%Y%m%d", errors="coerce"),
            "respiratoria": cid == CID_RESPIRATORIO,
            "bage": rd["MUNIC_RES"].str[:6] == BAGE,
            "menor5": unidade.isin(["2", "3"]) | ((unidade == "4") & (idade < 5)),
            "idoso": (unidade == "5") | ((unidade == "4") & (idade >= 60)),
        }
    )


def totais_por_dia(internacoes: pd.DataFrame, ultima_competencia: str) -> pd.DataFrame:
    """Contagem diária; corta os meses finais, em que ainda faltam internações."""
    dados = internacoes.drop_duplicates("aih").dropna(subset=["dia"])
    inicio = _periodo(PRIMEIRA_COMPETENCIA).start_time
    fim = (_periodo(ultima_competencia) - MESES_FOLGA).end_time.normalize()
    resp = dados["respiratoria"]
    recortes = {
        "resp_todas": resp,
        "resp_sem_bage": resp & ~dados["bage"],
        "resp_menor5": resp & dados["menor5"],
        "resp_60mais": resp & dados["idoso"],
        "controle_todas": ~resp,
    }
    grade = pd.date_range(inicio, fim, freq="D", name="dia")
    return pd.DataFrame(
        {
            nome: dados[f].groupby("dia").size().reindex(grade, fill_value=0)
            for nome, f in recortes.items()
        }
    )


def executar(pasta: Path | None = None) -> pd.DataFrame:
    conferir_municipios()
    if pasta:
        nomes = [p.name for p in pasta.iterdir() if p.suffix.lower() == ".dbc"]
    else:
        with ftplib.FTP(FTP_HOST, timeout=120) as ftp:
            ftp.login()
            ftp.cwd(FTP_PASTA)
            nomes = ftp.nlst("RDRS*")
    competencias = competencias_completas(nomes)
    por_competencia = {Path(n).stem.upper()[4:8]: Path(n).name for n in nomes}
    partes, entradas = [], []
    with tempfile.TemporaryDirectory() as temporaria:
        for c in competencias:
            nome = por_competencia[c]
            local = (pasta or Path(temporaria)) / nome
            if not pasta:
                baixar(nome, local)
            parte = filtrar(ler_dbc(local))
            print(f"  {nome}: {len(parte)} internações da região", flush=True)
            partes.append(parte)
            entradas.append(
                {
                    "categoria": "internacoes_sih",
                    "arquivo_local": "(apagado após a soma, LGPD)",
                    "url_origem": f"ftp://{FTP_HOST}{FTP_PASTA}/{nome}",
                    "tamanho_bytes": local.stat().st_size,
                    "sha256": sha256(local),
                }
            )
            if not pasta:
                local.unlink()
    diario = totais_por_dia(pd.concat(partes, ignore_index=True), competencias[-1])
    SAIDA.parent.mkdir(parents=True, exist_ok=True)
    diario.to_csv(SAIDA, sep=";")
    atualizar_manifesto(["internacoes_sih"], entradas, "DATASUS SIH-SUS (RD, RS)")

    print(f"\nInternações de {diario.index.min():%d/%m/%Y} a {diario.index.max():%d/%m/%Y}:")
    print(diario.agg(["sum", "mean"]).T.round(2).to_string())
    print("\nRespiratórias por mês (procure quedas ou meses vazios antes de continuar):")
    print(diario["resp_todas"].groupby(diario.index.to_period("M")).sum().to_string())
    print(f"\nSalvo em {SAIDA}")
    return diario


if __name__ == "__main__":
    argumentos = argparse.ArgumentParser()
    argumentos.add_argument("--pasta", type=Path, help="pasta com os RDRSaamm.dbc já baixados")
    executar(argumentos.parse_args().pasta)

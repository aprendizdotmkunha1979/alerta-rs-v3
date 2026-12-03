"""Estágio 1a — Coleta das séries de energia do ONS (geração, carga e CMO).

Também expõe os utilitários de CKAN/download/manifesto reutilizados por
`ingest_clima_hidro.py` e `ingest_previsao.py`, para que todas as fontes fiquem
registradas no mesmo `data/raw/ingestion_manifest.json`.

Arquivos já baixados só são baixados de novo se o ONS os atualizou depois do download
(`last_modified` do portal mais novo que o arquivo local). Assim o arquivo do mês/ano
corrente, que o ONS vai completando, fica em dia para a previsão atual.
"""

import hashlib
import json
import time
from datetime import UTC, datetime
from pathlib import Path

import requests

from config import ANOS_DESEJADOS, DATASETS_ONS_ENERGIA, MANIFEST_PATH, ONS_API_BASE, RAW_DIR


def buscar_recursos_dataset(slug: str) -> list[dict]:
    """Consulta a API CKAN do ONS e devolve os recursos (arquivos) do dataset."""
    resposta = requests.get(f"{ONS_API_BASE}/package_show", params={"id": slug}, timeout=30)
    if resposta.status_code == 200 and resposta.json().get("success"):
        return resposta.json()["result"].get("resources", [])

    busca = requests.get(
        f"{ONS_API_BASE}/package_search", params={"q": slug, "rows": 1}, timeout=30
    )
    busca.raise_for_status()
    resultados = busca.json()["result"]["results"]
    if not resultados:
        msg = f"Nenhum dataset encontrado no ONS para: {slug}"
        raise ValueError(msg)
    return resultados[0].get("resources", [])


def recurso_eh_csv_do_periodo(recurso: dict) -> bool:
    """Aceita apenas CSVs cujo nome/URL contenha um dos anos-alvo."""
    url = recurso.get("url", "")
    nome = recurso.get("name", "")
    eh_csv = recurso.get("format", "").upper() == "CSV" or url.lower().endswith(".csv")
    return eh_csv and any(ano in url or ano in nome for ano in ANOS_DESEJADOS)


def precisa_baixar(destino: Path, recurso: dict) -> bool:
    """Baixa se o arquivo não existe, está vazio ou foi atualizado no ONS depois do download."""
    if not destino.exists() or destino.stat().st_size == 0:
        return True
    modificado = recurso.get("last_modified") or recurso.get("metadata_modified")
    if not modificado:
        return False
    try:
        no_ons = datetime.fromisoformat(modificado)
    except ValueError:
        return False
    if no_ons.tzinfo is None:
        no_ons = no_ons.replace(tzinfo=UTC)  # o CKAN do ONS informa em UTC
    local = datetime.fromtimestamp(destino.stat().st_mtime, tz=UTC)
    return no_ons > local


def baixar_arquivo(url: str, destino: Path, tentativas: int = 3) -> None:
    """Baixa em stream para um `.part` e só promove ao nome final se completo."""
    destino.parent.mkdir(parents=True, exist_ok=True)
    temporario = destino.with_suffix(f"{destino.suffix}.part")

    for tentativa in range(1, tentativas + 1):
        try:
            with requests.get(url, stream=True, timeout=(30, 180)) as resposta:
                resposta.raise_for_status()
                with temporario.open("wb") as arquivo:
                    for chunk in resposta.iter_content(chunk_size=65536):
                        arquivo.write(chunk)
            temporario.replace(destino)
            return
        except requests.exceptions.RequestException as erro:
            temporario.unlink(missing_ok=True)
            if tentativa == tentativas:
                raise
            espera = tentativa * 5
            print(
                f"    [Aviso] Falha ({erro}). Nova tentativa em {espera}s "
                f"({tentativa}/{tentativas})"
            )
            time.sleep(espera)


def sha256(caminho: Path) -> str:
    h = hashlib.sha256()
    with caminho.open("rb") as arquivo:
        for bloco in iter(lambda: arquivo.read(1 << 20), b""):
            h.update(bloco)
    return h.hexdigest()


def registro_manifesto(categoria: str, caminho: Path, url: str, **extra) -> dict:
    """Entrada padronizada do manifesto (integridade + proveniência)."""
    return {
        "categoria": categoria,
        "arquivo_local": str(caminho),
        "url_origem": url,
        "tamanho_bytes": caminho.stat().st_size,
        "sha256": sha256(caminho),
        **extra,
    }


def atualizar_manifesto(categorias: list[str], entradas: list[dict], fonte: str) -> None:
    """Substitui no manifesto só as categorias coletadas agora, preservando as demais."""
    manifesto = {"arquivos": []}
    if MANIFEST_PATH.exists():
        manifesto = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))

    manifesto["arquivos"] = [
        e for e in manifesto.get("arquivos", []) if e["categoria"] not in categorias
    ] + entradas
    manifesto.setdefault("fontes", {})
    for categoria in categorias:
        manifesto["fontes"][categoria] = {
            "fonte": fonte,
            "coletado_em_utc": datetime.now(UTC).isoformat(),
        }

    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST_PATH.write_text(json.dumps(manifesto, indent=2, ensure_ascii=False), encoding="utf-8")


def coletar_datasets_ons(datasets: dict[str, str]) -> list[dict]:
    """Baixa os CSVs anuais/mensais de cada dataset do ONS (só os novos ou atualizados)."""
    entradas = []
    for categoria, slug in datasets.items():
        print(f"\nConsultando metadados de '{slug}'...")
        for recurso in filter(recurso_eh_csv_do_periodo, buscar_recursos_dataset(slug)):
            url = recurso["url"]
            destino = RAW_DIR / categoria / Path(url.split("?")[0]).name

            if precisa_baixar(destino, recurso):
                acao = "Atualizando" if destino.exists() else "Baixando"
                print(f"  -> {acao} {destino.name}...")
                baixar_arquivo(url, destino)
                time.sleep(0.5)
            else:
                print(f"  -> Em dia (ignorado): {destino.name}")

            entradas.append(
                registro_manifesto(
                    categoria, destino, url, ultima_modificacao_ons=recurso.get("last_modified")
                )
            )
    return entradas


def executar_ingestao() -> None:
    entradas = coletar_datasets_ons(DATASETS_ONS_ENERGIA)
    atualizar_manifesto(
        list(DATASETS_ONS_ENERGIA), entradas, "Portal Dados Abertos ONS (dados.ons.org.br)"
    )
    print(f"\nIngestão ONS (energia) concluída. Manifesto: {MANIFEST_PATH}")


if __name__ == "__main__":
    executar_ingestao()

"""Gera a página do celular para as UBSs (PWA instalável) com a previsão atual.

Escreve em site/:
    index.html, sw.js, manifest.webmanifest -> copiados de pwa/ (a página em si);
    previsao.json                           -> a previsão da hora mais recente;
    icone-*.png                             -> ícones para instalar no celular.

A página mostra o mesmo que o app (Streamlit): Usinas × Atmosfera = Risco, as ações e a
confiança do modelo. Os textos vêm de app_logica.termos_equacao, então os dois nunca
divergem. Depois de instalada ("Adicionar à tela de início"), funciona sem internet com a
última previsão salva e avisa quando ela está velha ou vencida.

O registrar_previsao.py chama este script todo dia; publique a pasta site/ no GitHub Pages
(workflow .github/workflows/pages.yml). Só há dados públicos agregados (LGPD).

    uv run python gerar_pwa.py
"""

import argparse
import hashlib
import json
import re
import shutil
from datetime import datetime
from pathlib import Path

import pandas as pd
from PIL import Image, ImageDraw

from app_logica import (
    ARQ_MODELO,
    NIVEIS_EXPOSICAO,
    TITULO_RISCO,
    acoes_exposicao,
    carregar_historico,
    carregar_horas,
    carregar_metadados,
    carregar_modelo,
    conferir_arquivos,
    conferir_com_metadados,
    cor_faixa,
    montar_linha_do_tempo,
    rotulo_faixa,
    termos_equacao,
    texto_acerto_faixa,
)
from config import FUSO

RAIZ = Path(__file__).resolve().parent
MODELOS_PWA = RAIZ / "pwa"
PASTA_SITE = RAIZ / "site"
ARQUIVOS_ESTATICOS = ("index.html", "sw.js", "manifest.webmanifest")
HORAS_HISTORICO = 168  # faixa de risco dos últimos 7 dias

# Cores do ícone (as mesmas do app): fundo índigo noturno e os três níveis de risco
COR_FUNDO = "#2F4B7C"
CORES_ICONE = ("#3E7C59", "#A8660A", "#B3261E")


def _iso(t) -> str:
    """Hora local do pipeline (sem fuso) -> ISO com o fuso, para o celular ler certo."""
    t = pd.Timestamp(t)
    return (t.tz_localize(FUSO) if t.tzinfo is None else t).isoformat()


def _sem_markdown(texto: str) -> str:
    return re.sub(r"\*\*(.+?)\*\*", r"\1", texto)


def montar_previsao(linha_tempo: pd.DataFrame, pacote: dict, sha: str) -> dict:
    """Conteúdo do previsao.json: a hora mais recente + o risco dos últimos 7 dias."""
    ultima = linha_tempo.iloc[-1]
    t = ultima["din_instante"]
    horizonte = int(pacote["horizonte_h"])
    latencia = int(pacote["latencia_dados_ons_h"])

    confianca = None
    if ultima["faixa"]:
        texto = _sem_markdown(texto_acerto_faixa(pacote, ultima["faixa"]))
        confianca = {
            "faixa": ultima["faixa"],
            "cor": cor_faixa(ultima["faixa"]),
            "texto": (
                f"Faixa {rotulo_faixa(ultima['faixa']).lower()} "
                f"(chance de início de {ultima['prob']:.0%}). {texto}"
            ),
        }

    recentes = linha_tempo[linha_tempo["din_instante"] > t - pd.Timedelta(hours=HORAS_HISTORICO)]
    return {
        "gerado_em": datetime.now().astimezone().isoformat(timespec="seconds"),
        "hora_dados": _iso(t),
        "valida_ate": _iso(t + pd.Timedelta(hours=horizonte)),
        "ultimo_dado_ons": _iso(t - pd.Timedelta(hours=latencia)),
        "risco": ultima["exposicao"],
        "termos": termos_equacao(ultima, float(pacote["limiar_mw"])),
        "acoes": list(acoes_exposicao(ultima)),
        "confianca": confianca,
        "historico": [
            {"t": _iso(h), "risco": r}
            for h, r in zip(recentes["din_instante"], recentes["exposicao"], strict=True)
        ],
        "rotulos_risco": {k: TITULO_RISCO[k].removeprefix("Risco ") for k in NIVEIS_EXPOSICAO},
        "cores_risco": {k: n.cor for k, n in NIVEIS_EXPOSICAO.items()},
        "modelo": sha[:8],  # a mesma da coluna Modelo da auditoria
    }


def desenhar_icone(lado: int) -> Image.Image:
    """Fundo índigo com os três níveis de risco (verde, ocre, vermelho) em círculos.

    Os círculos ficam no centro (zona segura dos ícones "maskable" do Android).
    """
    img = Image.new("RGB", (lado, lado), COR_FUNDO)
    desenho = ImageDraw.Draw(img)
    raio = lado * 0.085
    passo = lado * 0.22
    cy = lado / 2
    for i, cor in enumerate(CORES_ICONE):
        cx = lado / 2 + (i - 1) * passo
        desenho.ellipse(
            (cx - raio, cy - raio, cx + raio, cy + raio),
            fill=cor,
            outline="#FFFFFF",
            width=max(2, lado // 90),
        )
    return img


def gerar(linha_tempo: pd.DataFrame, pacote: dict, sha: str, pasta: Path = PASTA_SITE) -> Path:
    """Escreve a página completa em `pasta` e devolve o caminho do previsao.json."""
    pasta.mkdir(parents=True, exist_ok=True)
    for nome in ARQUIVOS_ESTATICOS:
        shutil.copyfile(MODELOS_PWA / nome, pasta / nome)
    for nome, lado in (("icone-192.png", 192), ("icone-512.png", 512), ("icone-apple.png", 180)):
        desenhar_icone(lado).save(pasta / nome)
    previsao = montar_previsao(linha_tempo, pacote, sha)
    caminho = pasta / "previsao.json"
    caminho.write_text(json.dumps(previsao, ensure_ascii=False, indent=1), encoding="utf-8")
    return caminho


def executar(forcar: bool = False) -> None:
    conferir_arquivos()
    pacote = carregar_modelo()
    linha_tempo = montar_linha_do_tempo(pacote, *carregar_horas())
    problemas = conferir_com_metadados(
        linha_tempo, pacote, carregar_metadados(), carregar_historico()
    )
    if problemas and not forcar:
        msg = f"Modelo e dados não batem com o treino ({'; '.join(problemas)}). Rode train.py."
        raise SystemExit(msg)
    sha = hashlib.sha256(ARQ_MODELO.read_bytes()).hexdigest()[:16]
    caminho = gerar(linha_tempo, pacote, sha)
    print(f"Página do celular: {caminho.parent}/ (previsão em {caminho.name})")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--forcar", action="store_true", help="gera mesmo se o modelo não bater")
    executar(ap.parse_args().forcar)

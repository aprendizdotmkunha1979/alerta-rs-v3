"""Alguma fonte nova melhora o modelo de despacho? Mede SÓ na validação (treino).

    uv run python testar_fontes_novas.py --baixar    (1ª vez: baixa e filtra Candiota)
    uv run python testar_fontes_novas.py             (só repete a conta)

Rode depois do features.py e do train.py. Não troca o produto, não altera o dataset e não
lê as horas de teste.

Cada grupo entra SOZINHO no Random Forest enxuto do config.py, com a mesma validação
walk-forward, calibração e corte de aviso (faixa alta) do produto:

    usinas           média de 24h de Candiota III e de Pampa Sul, separadas (dado que já temos)
    disponibilidade  MW disponíveis nas duas usinas e quanto disso está sem gerar
    motivo           parcela VERIFICADA por ordem de mérito e por inflexibilidade

O plano do ONS (colunas val_prog*) foi vetado pelos mentores: é descartado já no download.

Regra fixada ANTES de rodar. Um grupo PASSA se, contra o modelo atual:
    1. o Brier médio cair pelo menos GANHO_MINIMO;
    2. o Brier for menor em pelo menos DOBRAS_MINIMAS dobras;
    3. não houver mais avisos falsos por mês nem menos inícios avisados.
Hipótese principal: disponibilidade. Os outros dois são exploratórios: com três tentativas,
uma pode passar por acaso.
"""

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss

from comparar_avisos import CORTE_ALTA, prever_dobras, resumir
from config import (
    ANOS_DESEJADOS,
    ATRIBUTOS_RF_ENXUTO,
    BOOTSTRAP_BLOCO_DIAS,
    BOOTSTRAP_SORTEIOS,
    COL_TEMPO,
    FUSO,
    LATENCIA_H,
    RAW_DIR,
    SEMENTE,
)
from train import (
    atributos_enxutos,
    carregar_dados,
    criar_modelos,
    escolher_calibracao,
    eventos_de_inicio,
    previsoes_oof,
)

GANHO_MINIMO = 0.005  # a vantagem do Random Forest sobre a proximidade na validação (15/12)
DOBRAS_MINIMAS = 4  # das 5 dobras avaliadas
JANELA_H = 24
MINIMO_HORAS = 18  # da janela de 24h
USINAS = {"candiota3": "CANDIOTA", "pampa_sul": "PAMPA SUL"}
COL_MEDIA = "candiota_termica_mw_media_24h"

# pasta em data/raw -> (dataset no ONS, padrão do arquivo mensal, colunas guardadas)
FONTES = {
    "disponibilidade_candiota": (
        "disponibilidade_usina",
        r"DISPONIBILIDADE_USINA_(\d{4})_\d{2}\.csv$",
        ["val_dispoperacional"],
    ),
    "motivo_despacho_candiota": (
        "geracao-termica-despacho-2",
        r"GERACAO_TERMICA_DESPACHO-2_(\d{4})_\d{2}\.csv$",
        ["val_verifgeracao", "val_verifordemmerito", "val_verifinflexibilidade"],
    ),
}


# --------------------------------------------------------------------- coleta
def nome_curto(nomes: pd.Series) -> pd.Series:
    """CANDIOTA III / Candiota III -> candiota3; PAMPA SUL -> pampa_sul; outras -> vazio."""
    nomes = nomes.astype(str).str.upper()
    saida = pd.Series(pd.NA, index=nomes.index, dtype="object")
    for curto, trecho in USINAS.items():
        saida[nomes.str.contains(trecho, regex=False)] = curto
    return saida


def baixar() -> None:
    from ingest import (
        atualizar_manifesto,
        baixar_arquivo,
        buscar_recursos_dataset,
        precisa_baixar,
        registro_manifesto,
    )

    for pasta, (slug, padrao, valores) in FONTES.items():
        print(f"\n{slug}:")
        recursos = {}
        for r in buscar_recursos_dataset(slug):
            nome = Path(r.get("url", "").split("?")[0]).name
            achado = re.search(padrao, nome, re.IGNORECASE)
            if achado and achado.group(1) in ANOS_DESEJADOS:
                recursos[nome] = r
        if not recursos:
            raise SystemExit(f"Nenhum CSV mensal em '{slug}': confira o nome no portal do ONS.")
        entradas = []
        for nome, recurso in sorted(recursos.items()):
            destino = RAW_DIR / pasta / nome
            if precisa_baixar(destino, recurso):
                bruto = destino.with_suffix(".bruto")
                baixar_arquivo(recurso["url"], bruto)
                colunas = ["din_instante", "nom_usina", *valores]
                try:
                    df = pd.read_csv(bruto, sep=";", usecols=colunas, low_memory=False)
                finally:
                    bruto.unlink(missing_ok=True)
                df = df[nome_curto(df["nom_usina"]).notna()]
                parcial = destino.with_suffix(".parcial")
                df.to_csv(parcial, sep=";", index=False)
                parcial.replace(destino)  # só vira o arquivo final depois de completo
                print(f"  -> {nome}: {len(df)} linhas de Candiota")
            entradas.append(registro_manifesto(pasta, destino, recurso["url"]))
        atualizar_manifesto([pasta], entradas, "Portal Dados Abertos ONS, só Candiota")


# -------------------------------------------------------------------- leitura
def ler_por_usina(pasta: str, valores: list[str]) -> pd.DataFrame:
    """Uma linha por hora; colunas (valor, usina). Vazio quando não há registro."""
    arquivos = sorted((RAW_DIR / pasta).glob("*.csv"))
    if not arquivos:
        raise SystemExit(f"Sem arquivos em {RAW_DIR / pasta}: rode com --baixar.")
    partes = []
    for arq in arquivos:
        df = pd.read_csv(
            arq, sep=";", usecols=["din_instante", "nom_usina", *valores], low_memory=False
        )
        df["usina"] = nome_curto(df["nom_usina"])
        partes.append(df.dropna(subset=["usina"]))
    df = pd.concat(partes, ignore_index=True)
    faltam = set(USINAS) - set(df["usina"])
    if faltam:
        raise SystemExit(f"{pasta}: nenhuma linha de {sorted(faltam)}. Confira os nomes.")
    df["hora"] = pd.to_datetime(df["din_instante"]).dt.floor("h")
    tabela = df.groupby(["hora", "usina"])[valores].sum(min_count=1).unstack("usina")  # noqa: PD010
    return tabela.reindex(pd.date_range(tabela.index.min(), tabela.index.max(), freq="h"))


def atraso_h(nome: str, tabela: pd.DataFrame) -> int:
    """Atraso usado: o LATENCIA_H do projeto ou o medido agora, o que for maior."""
    agora = pd.Timestamp.now(tz=FUSO).tz_localize(None).floor("h")
    ultima = tabela.dropna(how="all").index.max()
    medido = int((agora - ultima).total_seconds() // 3600)
    usado = max(LATENCIA_H, medido)
    aviso = "" if medido <= LATENCIA_H else "  <- mais atrasada que o LATENCIA_H do projeto"
    print(f"  {nome:<16} último dado {ultima} | atraso {medido}h | usado {usado}h{aviso}")
    return usado


def media_conhecida(serie, atraso: int):
    """Média de 24h que já estava publicada em t (só passado)."""
    media = serie.rolling(JANELA_H, min_periods=MINIMO_HORAS).mean()
    media.index = media.index + pd.Timedelta(hours=atraso)
    return media


def montar_grupos() -> tuple[pd.DataFrame, dict[str, list[str]]]:
    print("Atraso de cada fonte (a 1ª é a que o modelo já usa):")
    geracao = ler_por_usina("geracao_horaria", ["val_geracao"])["val_geracao"]
    disp = ler_por_usina("disponibilidade_candiota", ["val_dispoperacional"])["val_dispoperacional"]
    valores = FONTES["motivo_despacho_candiota"][2]
    motivo = ler_por_usina("motivo_despacho_candiota", valores)

    usinas = media_conhecida(geracao, atraso_h("geração", geracao))
    usinas.columns = [f"nova_{u}_media_24h" for u in usinas.columns]

    atraso = atraso_h("disponibilidade", disp)
    # As duas usinas precisam ter dado: somar só uma pareceria uma parada
    total = disp.sum(axis=1, min_count=len(USINAS))
    gerado = geracao.sum(axis=1, min_count=1).reindex(total.index)
    disponibilidade = pd.DataFrame(
        {
            "nova_disp_total_mw": media_conhecida(total, atraso),
            "nova_disp_sem_gerar_mw": media_conhecida(total - gerado, atraso),
        }
    )

    atraso = atraso_h("motivo", motivo)
    soma = motivo.T.groupby(level=0).sum(min_count=1).T
    base = media_conhecida(soma["val_verifgeracao"], atraso)
    base = base.where(base > 1)  # usinas paradas: parcela indefinida
    parcelas = pd.DataFrame(
        {
            "nova_parcela_merito": media_conhecida(soma["val_verifordemmerito"], atraso) / base,
            "nova_parcela_inflex": media_conhecida(soma["val_verifinflexibilidade"], atraso) / base,
        }
    )
    grupos = {"usinas": usinas, "disponibilidade": disponibilidade, "motivo": parcelas}
    tabela = pd.concat(grupos.values(), axis=1).rename_axis(COL_TEMPO).reset_index()
    return tabela, {nome: list(g.columns) for nome, g in grupos.items()}


# ------------------------------------------------------------------ comparação
def brier_dobras(prev: pd.DataFrame) -> pd.Series:
    return pd.Series(
        {int(k): brier_score_loss(g["y"], g["prob"]) for k, g in prev.groupby("dobra")}
    )


def sorteios_melhor(atual: pd.DataFrame, novo: pd.DataFrame) -> float:
    """Fração dos sorteios de semanas inteiras em que o grupo novo erra menos."""
    par = atual[[COL_TEMPO, "y", "prob"]].merge(novo[[COL_TEMPO, "prob"]], on=COL_TEMPO)
    dif = (par["prob_y"] - par["y"]) ** 2 - (par["prob_x"] - par["y"]) ** 2
    bloco = (par[COL_TEMPO] - par[COL_TEMPO].min()).dt.days // BOOTSTRAP_BLOCO_DIAS
    por_bloco = dif.groupby(bloco).sum().to_numpy()
    rng = np.random.default_rng(SEMENTE)
    idx = rng.integers(0, len(por_bloco), (BOOTSTRAP_SORTEIOS, len(por_bloco)))
    return float((por_bloco[idx].sum(axis=1) < 0).mean())


def executar() -> dict[str, bool]:
    df, features, _ = carregar_dados()
    treino = df[df["conjunto"] == "treino"].reset_index(drop=True)  # o teste não entra
    novas, grupos = montar_grupos()
    treino = treino.merge(novas, on=COL_TEMPO, how="left")

    confere = treino[[f"nova_{u}_media_24h" for u in USINAS]].sum(axis=1, min_count=2)
    correlacao = confere.corr(treino[COL_MEDIA])
    print(f"\nConferência: usinas somadas x média de 24h do dataset, correlação {correlacao:.3f}")
    if not correlacao > 0.95:
        raise SystemExit(
            "As usinas não batem com o dataset. Rode o features.py de novo; se o ONS estiver "
            f"mais de {LATENCIA_H}h atrasado, atualize a coleta antes."
        )
    vazias = treino[[c for g in grupos.values() for c in g]].isna().mean() * 100
    print("Horas de treino sem dado (%):\n" + vazias.round(1).to_string())

    modelo = criar_modelos()["random_forest_enxuto"]
    base = atributos_enxutos(features, ATRIBUTOS_RF_ENXUTO)
    eventos = eventos_de_inicio(treino)
    prev, linhas = {}, []
    for nome, extras in {"atual": [], **grupos}.items():
        oof = previsoes_oof(modelo, treino, [*base, *extras], "completo")
        metodo, _, _ = escolher_calibracao(oof)
        prev[nome] = prever_dobras(oof, metodo)
        r = resumir(nome, prev[nome], CORTE_ALTA, eventos)
        linhas.append({**r, "brier": brier_dobras(prev[nome]).mean()})

    dobras = pd.DataFrame({n: brier_dobras(p) for n, p in prev.items()})
    print("\nBrier por dobra da validação (menor = melhor):\n" + dobras.round(3).to_string())
    resumo = pd.DataFrame(linhas).set_index("opcao")
    print("\nAvisos na validação, faixa alta:\n" + resumo.round(3).to_string())

    atual, veredito = resumo.loc["atual"], {}
    print()
    for nome in grupos:
        r = resumo.loc[nome]
        ganho = atual["brier"] - r["brier"]
        melhores = int((dobras[nome] < dobras["atual"]).sum())
        passou = (
            ganho >= GANHO_MINIMO
            and melhores >= DOBRAS_MINIMAS
            and r["falsos_por_mes"] <= atual["falsos_por_mes"]
            and r["inicios_avisados"] >= atual["inicios_avisados"]
        )
        veredito[nome] = bool(passou)
        papel = "principal" if nome == "disponibilidade" else "exploratório"
        print(
            f"{nome:<16} ({papel}): {'PASSOU' if passou else 'NÃO PASSOU'} | ganho de Brier "
            f"{ganho:+.4f} | melhor em {melhores} de {len(dobras)} dobras e em "
            f"{sorteios_melhor(prev['atual'], prev[nome]):.0%} dos sorteios"
        )
    return veredito


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--baixar", action="store_true", help="baixa as fontes novas antes")
    if ap.parse_args().baixar:
        baixar()
    executar()

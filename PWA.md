# Página do celular para as UBSs (PWA)

O painel Streamlit (`app.py`) é para quem **analisa**: coordenação, equipe do projeto e banca.
A página do celular é para quem **age** na UBS: uma tela só, com o risco de concentração de
poluentes nas próximas 48h, o porquê, o que fazer e a confiança do modelo.

Ela é instalável ("Adicionar à tela de início"), abre como um app e funciona sem internet com
a última previsão salva. Os textos vêm das mesmas funções do painel
(`app_logica.termos_equacao`), então os dois sempre dizem a mesma coisa.

## Arquivos

| Arquivo | Papel |
|---|---|
| `pwa/index.html` | A página (HTML, CSS e JavaScript, sem bibliotecas) |
| `pwa/sw.js` | Service worker: guarda a página e a última previsão para usar sem internet |
| `pwa/manifest.webmanifest` | Nome, cores e ícones do app instalado |
| `gerar_pwa.py` | Gera `site/` com a página, os ícones e o `previsao.json` da hora mais recente |
| `site/` | O que vai para o ar (versionar no Git) |
| `.github/workflows/pages.yml` | Publica `site/` no GitHub Pages a cada push que a mude |

## Rotina diária

O `registrar_previsao.py` já gera a página. A rotina é a mesma da auditoria, com o `site/` no
commit:

```bash
uv run python ingest.py && uv run python ingest_clima_hidro.py && uv run python ingest_previsao.py
uv run python features.py && uv run python train.py
uv run python registrar_previsao.py
git add auditoria/previsoes.csv site/
git commit -m "auditoria: previsão de $(date +%d/%m)" && git push
```

Para gerar só a página: `uv run python gerar_pwa.py`. Para ver no computador antes de
publicar: `cd site && python -m http.server 8000` e abrir http://localhost:8000.

## Publicar (uma vez só)

1. Confirme que `site/` **não** está no `.gitignore`.
2. No GitHub: *Settings > Pages > Build and deployment > Source: GitHub Actions*.
3. Faça o push. A aba *Actions* mostra o workflow "Página das UBSs"; no fim aparece o
   endereço, no formato `https://<usuario>.github.io/<repositorio>/`.

O GitHub Pages gratuito exige repositório público. A página só tem dados públicos agregados
(ONS e Open-Meteo), sem nenhum dado pessoal (LGPD).

## Instalar no celular

- **Android (Chrome):** abrir o endereço, menu ⋮ > *Instalar app* (ou *Adicionar à tela
  inicial*).
- **iPhone (Safari):** abrir o endereço, botão de compartilhar > *Adicionar à Tela de Início*.

Depois da primeira abertura com internet, a página funciona sem conexão e mostra a última
previsão salva.

## Avisos que a página mostra sozinha

| Situação | Aviso |
|---|---|
| Previsão feita há mais de 24h, ainda válida | Amarelo: ainda vale, mas pode haver uma mais nova |
| Previsão vencida (passou das 48h) | Vermelho: não usar o risco para decidir e avisar a equipe do projeto |
| Celular sem internet | Amarelo: mostrando a última previsão salva |

O aviso de previsão vencida é a proteção mais importante: se a rotina diária parar, a UBS
fica sabendo em vez de confiar numa previsão velha.

## Atualizar a página

Ao mudar `pwa/index.html` ou os ícones, troque `VERSAO` em `pwa/sw.js` (ex.:
`candiota-48h-v2`), para os celulares já instalados baixarem a versão nova.

## Testes

O teste de fumaça (`testes/teste_fumaca.py`) gera a página em uma pasta temporária e confere
que ela está completa e que diz o mesmo que o painel na hora mais recente.

# Como trabalhar neste repositório

Padrão único para a equipe: Felipe, João, Juliano, Marina e Thirza. A divisão de tarefas
está na planilha *Divisão de tarefas da equipe — V3*.

## 1. Configuração da máquina (uma vez por pessoa)

```bash
# Identidade: use o mesmo e-mail da sua conta do GitHub
git config --global user.name "Seu Nome"
git config --global user.email "seu-email@exemplo.com"

# Padrões da equipe
git config --global init.defaultBranch main
git config --global pull.rebase true          # git pull sem commits de merge à toa
git config --global fetch.prune true          # apaga localmente branches já removidas no GitHub
git config --global core.autocrlf input       # Windows: use "true" no lugar de "input"

# Autenticação no GitHub (escolha uma)
gh auth login                                 # GitHub CLI, mais simples
# ou crie uma chave SSH e cadastre em GitHub > Settings > SSH and GPG keys
```

Instale também o **uv** (https://docs.astral.sh/uv/). No VS Code, instale as extensões
**Ruff** e **EditorConfig**.

## 2. Primeiro uso do repositório

```bash
git clone <url-do-repositório>
cd alerta-rs-v3
uv sync                        # cria o ambiente com o Python do .python-version
uv run pre-commit install      # liga as checagens automáticas no git commit
uv run python testes/teste_fumaca.py   # confere se tudo roda (1–2 min, sem internet)
```

## 3. Fluxo de trabalho

```
main (protegida) ←── pull request ←── nome/tarefa
```

1. **Atualize a main antes de começar:** `git switch main && git pull`.
2. **Crie uma branch por tarefa:** `git switch -c nome/tarefa`.
   - Padrão do nome: `primeironome/assunto-curto`, minúsculo, sem acento, com hífen.
   - Exemplos: `felipe/coleta-previsao`, `joao/calibracao-sigmoide`, `juliano/app-cartao`,
     `marina/auditoria-diaria`, `thirza/slides`.
3. **Faça commits pequenos.** O pre-commit roda o Ruff sozinho. Se ele corrigir algo, faça
   `git add` de novo e repita o commit.
4. **Envie e abra o pull request:** `git push -u origin nome/tarefa`, depois abra o PR no
   GitHub ou com `gh pr create`. O modelo de PR já traz o checklist.
5. **Revisão:** a Marina revisa (ou outra pessoa, se o PR for dela). A CI precisa passar.
6. **Integração:** use **Squash and merge**. A branch é apagada automaticamente.
7. **Feche a tarefa na planilha** (Status = Feito).

## 4. Mensagens de commit

Em português, no imperativo, com até ~70 caracteres na primeira linha:

```
Passo 6: coleta real e conferência da API de previsão     ← fecha um passo
Corrige leitura do CMO quando o arquivo vem vazio          ← correção
Adiciona cartão de faixa de confiança no app               ← funcionalidade
```

Se precisar, deixe uma linha em branco e explique o **porquê** nas linhas seguintes.

## 5. O que nunca vai para o Git

Dados (`data/raw`, `data/processed`), modelos (`*.joblib`), `mlruns/`, `artifacts/`,
`.env` e senhas. O `.gitignore` já barra esses arquivos, e o pre-commit barra qualquer
arquivo acima de 500 KB. As exceções versionadas são `ingestion_manifest.json`,
`cleaning_history.json`, `models/alerta_metadata.json` e `auditoria/previsoes.csv`.

## 6. Regras do projeto (resumo)

- Parâmetros só no `config.py`. Mudou? Avise no grupo.
- Nada é escolhido olhando o teste.
- Variável nova passa no checklist anti-vazamento e no `teste_vazamento_previsao.py`.
- Cada entrega fecha com um passo novo no `PASSO_A_PASSO.md`.

## 7. Configuração do GitHub (só quem criar o repositório)

1. Criar o repositório (privado, se preferirem) e enviar esta pasta:
   `git remote add origin <url>` e `git push -u origin main`.
2. **Settings → Collaborators:** convidar as outras 4 pessoas com permissão *Write*.
3. **Settings → General → Pull Requests:**
   - deixar marcado só **Allow squash merging**;
   - marcar **Automatically delete head branches**.
4. **Settings → Rules → Rulesets → New branch ruleset**, aplicado à `main`:
   - Restrict deletions;
   - Block force pushes;
   - Require a pull request before merging, com 1 aprovação;
   - Require status checks to pass: adicionar **Ruff + teste de fumaça**, que aparece
     depois da primeira execução da CI.
5. Opcional: **Settings → Branches → Default branch** = `main` (já é o padrão).

# GrafosSantaCasa

Aplicação interativa para explorar a coocorrência de diagnósticos secundários em internações por insuficiência cardíaca registradas no SIH/SUS.

## Recorte da análise

A análise considera internações do estado do Rio de Janeiro (RJ), entre janeiro e dezembro de 2025, cujo diagnóstico principal pertence à categoria I50 da CID-10. Cada internação (AIH) é uma unidade de análise; os diagnósticos secundários são os nós da rede, e uma ligação indica que dois diagnósticos aparecem juntos na mesma internação.

A coocorrência descreve presença conjunta no registro. Ela não demonstra causalidade, ordem temporal ou associação entre pacientes.

## O que a aplicação apresenta

- Resumo das internações selecionadas e da rede construída.
- Rankings de centralidade dos diagnósticos.
- Pares de diagnósticos e comparação entre coocorrência observada e esperada.
- Comunidades identificadas pelo método de Louvain.
- Visualizações interativas da rede.
- População, critérios de seleção e definições analíticas.

## Requisitos

- Python 3.10 ou superior.
- Os pacotes listados em `requirements.txt`.

## Como executar

No Windows, abra o PowerShell na pasta do projeto e execute:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

No macOS ou Linux, use:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

O Streamlit exibirá o endereço local da aplicação no terminal (normalmente `http://localhost:8501`).

## Dados

A aplicação procura os arquivos Parquet mensais no cache local:

```text
dados_sih_cache/RD/2025/RJ/RD_RJ_2025_MM.parquet
```

São necessários os arquivos de `MM=01` a `MM=12`, com a coluna `DIAG_PRINC` e, quando disponíveis, as colunas `DIAGSEC1` a `DIAGSEC9`. Os arquivos existentes no cache são usados sem novo download. Se algum mês estiver ausente, a aplicação informa quais arquivos faltam.

O módulo de análise também permite buscar meses ausentes via PySUS quando chamado com `download_missing=True`. Esse download não é iniciado automaticamente pela interface. Para preservar dados locais, o cache está listado no `.gitignore` e não deve ser enviado ao repositório.

O dicionário CID-10 revisado usado para exibir descrições está em `dicionario_cid10_pesquisa_revisado.json`.

## Estrutura do projeto

- `app.py`: interface interativa em Streamlit.
- `analysis.py`: carregamento dos dados e cálculos da rede.
- `dicionario_cid10_pesquisa_revisado.json`: descrições CID-10 revisadas para a pesquisa.
- `notebook_IC_final.ipynb` e `mini_notebook_rede_IC_SIH_SUS.ipynb`: notebooks de análise e exploração.
- `requirements.txt`: dependências Python.

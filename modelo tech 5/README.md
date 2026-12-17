# Predição de Diabetes Gestacional — CDC Natality 2023

Projeto de ML que prevê **diabetes gestacional (DMG)** com dados de nascimentos dos EUA (CDC/NCHS, 2023) e compara **Regressão Logística** e **Random Forest**, com explicação das previsões (odds ratios e SHAP).

- **Dados:** amostra sistemática de 200 mil dos ≈ 3,6 milhões de nascimentos ([fonte oficial](https://ftp.cdc.gov/pub/Health_Statistics/NCHS/Datasets/DVS/natality/Nat2023us.zip)).
- **Alvo:** `RF_GDIAB` (DMG diagnosticado), prevista só com informações disponíveis **antes** da triagem.
- **Etapas:** download → auditoria de vazamento de dados → pipeline → validação cruzada → algoritmo genético de hiperparâmetros → teste → explicabilidade → modelo final salvo em `.joblib`.

## Requisitos

| Item | Detalhe |
|---|---|
| Python | 3.11 ou superior (testado com 3.14) |
| **7-Zip** | **Obrigatório.** O ZIP do CDC usa compressão Deflate64, que o Python não abre. |
| Espaço em disco | ≈ 6 GB livres (ZIP de ≈ 230 MB + arquivo extraído de ≈ 4,9 GB) |
| Internet | Para baixar o ZIP do CDC e instalar as bibliotecas |

## Passo a passo

### 1. Instalar o 7-Zip

| Sistema | Comando / link |
|---|---|
| **Windows** | Instalador em [7-zip.org](https://www.7-zip.org/) (opções padrão) **ou** `winget install 7zip.7zip` |
| macOS | `brew install sevenzip` |
| Linux (Debian/Ubuntu) | `sudo apt install p7zip-full` |
| Google Colab | Nada a fazer: o notebook instala sozinho |

No Windows não é preciso reiniciar nem mexer no PATH: o notebook procura o 7-Zip em `C:\Program Files\7-Zip`. Sem ele, o notebook tenta baixar uma versão portátil; se a rede bloquear, a Seção 3.1 para com erro. Nesse caso, instale o 7-Zip e execute a célula de novo.

### 2. Criar o ambiente Python

Na pasta do projeto:

```bash
python -m venv .venv
```

Ative o ambiente:

```bash
.venv\Scripts\activate          # Windows (PowerShell ou CMD)
source .venv/bin/activate       # macOS / Linux
```

Instale as bibliotecas:

```bash
pip install -r requirements.txt
```

> PowerShell bloqueou a ativação? Rode `Set-ExecutionPolicy -Scope Process Bypass` e ative de novo.

### 3. Abrir o notebook

**VS Code (recomendado):** abra a **pasta raiz do projeto**, instale as extensões *Python* e *Jupyter*, abra `Base/natality_diabetes_gestacional_logreg_rf.ipynb` e escolha o kernel `.venv` (canto superior direito).

**Alternativa (navegador):** `pip install jupyterlab`, depois `jupyter lab` e abra o mesmo arquivo.

### 4. Executar

Clique em **Run All** (ou execute as células em ordem, de cima para baixo).

- **Tempo:** ≈ 15 min. A primeira execução soma o download (≈ 230 MB) e a extração (≈ 4,9 GB).
- **Seção 3.1:** baixa e extrai os dados. Se a conexão cair, execute a célula de novo: o download continua de onde parou.
- Os dados ficam em `~/dados_natalidade_cdc` (fora do OneDrive). Podem ser apagados depois; serão baixados de novo na próxima execução.

### 5. Resultados

- **Gráficos e conclusões:** no próprio notebook (Seções 10 a 13).
- **Modelo final:** `modelo_dmg_logreg.joblib`, salvo na pasta do notebook (`Base/`) pela Seção 12.2.

## Usar o modelo salvo

```python
import joblib
import pandas as pd

modelo = joblib.load("Base/modelo_dmg_logreg.joblib")
print(modelo.feature_names_in_)            # as 15 features esperadas na entrada

# X: DataFrame com essas colunas
# modelo.predict(X)                        # 0 = sem DMG, 1 = com DMG
# modelo.predict_proba(X)[:, 1]            # probabilidade (não calibrada: serve para ranquear)
```

> Estudo acadêmico: **não** é dispositivo de apoio à decisão clínica nem substitui a triagem universal.

## Ajustes rápidos

| O que | Onde | Efeito |
|---|---|---|
| `N_LINHAS`, `PASSO_AMOSTRAGEM` | Célula de importações (Seção 1) | Tamanho da amostra (padrão: 200 mil, 1 a cada 18 nascimentos). Mais linhas = mais tempo. |
| `PISO_PRECISION` | Seção 8.3 | Precision mínima aceita pelo algoritmo genético (padrão: 1,8× a prevalência ≈ 0,15). Piso maior = menos exames desnecessários, mais casos perdidos. |

Os números citados nos textos do notebook são da **execução de referência**; ao mudar esses parâmetros, eles mudam.

## Problemas comuns

| Sintoma | Solução |
|---|---|
| `7-Zip não encontrado` ou falha na extração (Seção 3.1) | Instale o 7-Zip (passo 1) e execute a célula 3.1 de novo. |
| `Espaço insuficiente` | Libere ≈ 6 GB em disco. |
| Arquivo extraído menor que o esperado | A célula detecta, apaga e extrai de novo sozinha. |
| Saídas de texto cortadas no VS Code | Abra a **pasta raiz** do projeto: `.vscode/settings.json` já aumenta o limite de linhas. |
| O notebook aberto no VS Code mostra uma versão antiga | `File → Revert File`, ou feche e reabra o arquivo. |

## Estrutura do repositório

```text
.
├── README.md
├── requirements.txt
├── .gitignore
├── .vscode/settings.json                          # limite de linhas das saídas do notebook
└── Base/
    ├── natality_diabetes_gestacional_logreg_rf.ipynb   # projeto completo (download dos dados incluído)
    └── modelo_dmg_logreg.joblib                        # modelo final (gerado pelo notebook)
```

O notebook é **autossuficiente**: baixa, extrai e prepara os dados sozinho (Seções 3 e 4); não há outro arquivo a executar antes.

# Cuidar Delas AI: relatório técnico

Tech Challenge Fase 5 (Hackathon IADT, POSTECH). Ferramenta de apoio à decisão clínica em saúde da mulher, com dois fluxos: mama e síndrome dos ovários policísticos (SOP).

> A Cuidar Delas AI é uma ferramenta de apoio. Não faz diagnóstico, não prescreve e não substitui a decisão da profissional responsável.

## Problema

Profissionais de saúde da mulher precisam priorizar casos com pouco tempo e informação dispersa em exames, relatos e protocolos. O projeto ajuda em dois cenários:

- **Mama:** a partir de medidas de exame, indica a **prioridade de investigação** (alta ou baixa) e o escore do modelo. A ferramenta nunca escreve "maligno" nem "benigno".
- **SOP:** indica se os **achados são compatíveis com SOP** (sim ou não), sempre com a ressalva "requer avaliação médica".

Em cada análise a profissional recebe: o resultado do modelo, os fatores que mais pesaram (SHAP), os termos críticos encontrados no relato da paciente (texto ou áudio WAV via Azure, opcional), uma explicação em linguagem natural com fontes citadas de protocolos públicos (INCA e Ministério da Saúde) e o aviso de apoio à decisão. Tudo fica registrado em auditoria.

### Continuidade das fases

O projeto reaproveita o que cada fase entregou, reescrito para este cenário (nenhum código foi copiado de outro projeto do grupo):

| Fase | O que veio |
|---|---|
| 1 | Métricas além da acurácia e a discussão de falso negativo contra falso positivo (notebooks e `*_metrics.json`) |
| 2 | Variáveis clínicas com faixa e tipo, modelo de SOP com SHAP, carga de modelos em joblib, API FastAPI por versão, fábrica de provedores de LLM, logs estruturados, métricas Prometheus, CI |
| 3 | Grafo LangGraph, RAG com PGVector e embeddings `bge-m3`, loaders de PDF com fonte e página, bloqueio de prescrição direta, tabela `log_auditoria`, Docker Compose |
| 4 | Normalização de texto sem acento, termos críticos em YAML versionado, pseudonimização do identificador, transcrição de áudio WAV via Azure (opcional) |
| 5 | Os dois fluxos de ponta a ponta no mesmo grafo, interface Streamlit, saída em linguagem de apoio, base de conhecimento em português, execução com um comando |

O mapeamento arquivo a arquivo está em `docs/continuidade-fases.md`.

## Dados

| | Mama | SOP |
|---|---|---|
| Base | Breast Cancer Wisconsin (Diagnostic), via `sklearn.datasets.load_breast_cancer` | PCOS (Kaggle, `prasoonkottarathil/polycystic-ovary-syndrome-pcos`), planilha `Full_new` |
| Amostras | 569 | 541 pacientes |
| Variáveis usadas | 10 medidas "mean" de núcleos celulares | 20 variáveis clínicas e de ultrassom (as mesmas da Fase 2) |
| Classe positiva | 37,3% (alvo invertido: 1 = maligno) | 32,7% (177 pacientes com SOP) |
| Licença | Dados públicos e anonimizados distribuídos com o scikit-learn | CC BY-NC-SA 4.0 (conferida na API pública do Kaggle): uso acadêmico, não comercial, com atribuição |

Os dois conjuntos são públicos e anonimizados, sem identificadores de pacientes. O recorte da SOP (`data/sop/pcos.csv`) está versionado com a mesma licença; o script `scripts/baixar_sop.py` o regenera por download anônimo.

**O fluxo de mama usa o Wisconsin de forma provisória.** É uma base clássica de medidas de núcleos celulares, adequada para demonstrar o pipeline, mas não representa o fluxo clínico real de rastreamento. Um modelo próprio da equipe (Leo) deve substituí-lo (ver "Próximos passos").

### EDA e preparação

As análises estão em `notebooks/01_mama_eda_modelos.ipynb` e `notebooks/02_sop_eda_modelos.ipynb`.

- **Desbalanceamento moderado** nos dois casos (37% e 33% de positivos). Por isso o split e a validação cruzada são estratificados e o Random Forest usa `class_weight="balanced"`.
- **Mama:** raio, perímetro e área são quase colineares (r > 0,98). Isso não prejudica o Random Forest e é contido pela regularização da regressão logística. Usamos apenas as 10 features "mean" para que o formulário seja preenchível por uma pessoa.
- **SOP:** `Cycle(R/I)` vem como 2 (regular) e 4 (irregular), com um valor 5; o treino converte para 1 = irregular. A coluna `AMH(ng/mL)` traz um valor textual inválido, convertido em ausente. Há 3 valores ausentes no total (AMH, estado civil e consumo de fast food, um de cada), imputados pela **mediana dentro do pipeline**, o que evita vazamento entre as dobras da validação cruzada.
- **Separação:** 80% treino e 20% teste estratificados (`random_state=42`); o teste só é usado para relatar métricas, nunca para escolher o modelo.
- **Escala:** `StandardScaler` na regressão logística; o Random Forest não precisa dela.

## Modelos e métricas

Dois modelos por fluxo: **Regressão Logística** (`max_iter=1000`, com escala) e **Random Forest** (300 árvores, `class_weight="balanced"`). O vencedor é escolhido pelo maior **recall da classe positiva na validação cruzada estratificada de 5 dobras**, calculada só no treino. Os números abaixo vêm de `models/mama_metrics.json` e `models/sop_metrics.json`.

### Mama (classe positiva: prioridade de investigação alta)

| Modelo | Recall (CV) | F1 (CV) | Recall (teste) | Precisão (teste) | F1 (teste) | Acurácia (teste) |
|---|---|---|---|---|---|---|
| Regressão Logística | 0,894 | 0,918 | 0,929 | 0,886 | 0,907 | 0,930 |
| **Random Forest (vencedor)** | **0,924** | 0,926 | 0,929 | 0,907 | 0,918 | 0,939 |

### SOP (classe positiva: achados compatíveis com SOP)

| Modelo | Recall (CV) | F1 (CV) | Recall (teste) | Precisão (teste) | F1 (teste) | Acurácia (teste) |
|---|---|---|---|---|---|---|
| Regressão Logística | 0,823 | 0,836 | 0,861 | 0,861 | 0,861 | 0,908 |
| **Random Forest (vencedor)** | **0,837** | 0,846 | 0,833 | 0,882 | 0,857 | 0,908 |

A diferença entre os modelos é pequena. Na SOP a regressão logística tem recall de teste maior (0,861 contra 0,833), mas o critério de escolha foi a validação cruzada, que usa mais dados e é menos sensível ao acaso de um único conjunto de teste. O conjunto de teste é pequeno (114 casos na mama e 109 na SOP); a partir dos recalls, isso equivale a 3 falsos negativos em 42 positivos na mama (nos dois modelos) e a 5 (regressão logística) ou 6 (Random Forest) falsos negativos em 36 positivos na SOP. Uma diferença de um ou dois casos muda o recall em vários pontos percentuais, então as comparações não são conclusivas.

![Matriz de confusão do Random Forest, mama](figuras/mama_confusao_random_forest.png){ width=48% }
![Matriz de confusão do Random Forest, SOP](figuras/sop_confusao_random_forest.png){ width=48% }

### Por que o recall da classe positiva é a métrica central

A acurácia esconde o erro que mais importa. O custo dos dois tipos de erro é assimétrico:

- **Mama.** Um falso negativo é um caso que merecia investigação, mas recebe "prioridade baixa": pode não ser investigado e o diagnóstico atrasa. Um falso positivo recebe "prioridade alta" e a investigação mostra que não era nada: custa um exame a mais e ansiedade, e a profissional revisa o caso.
- **SOP.** Um falso negativo é uma paciente com achados compatíveis que recebe "não" e pode deixar de ser avaliada, atrasando o cuidado. Um falso positivo gera uma consulta ou exame que descarta a hipótese.

Nos dois fluxos o falso negativo é o erro caro, então otimizamos e escolhemos o modelo pelo recall. A precisão e o F1 acompanham como métricas secundárias, para não aceitar um modelo que marque todo mundo como positivo.

### Explicabilidade (SHAP)

Cada resposta traz os fatores que mais pesaram, calculados com SHAP sobre a probabilidade da classe positiva (explicação local, com um fundo de 50 amostras de treino). A contribuição positiva aumenta a probabilidade. Esses fatores aparecem na interface e entram no prompt do LLM. Os gráficos abaixo mostram a importância global (média do valor absoluto da contribuição) em casos do conjunto de teste.

![Importância global SHAP, mama](figuras/mama_shap_global.png){ width=48% }
![Importância global SHAP, SOP](figuras/sop_shap_global.png){ width=48% }

## Orquestração

A análise é um grafo LangGraph (`src/cuidar_delas/grafo.py`) executado uma vez por análise. Os nós, em ordem:

1. `validar_entrada`: confere o fluxo e os campos (faixa e tipo). Se houver erro, o grafo salta direto para a auditoria e a análise é rejeitada (422).
2. `analisar_relato`: detecta termos críticos no relato (YAML versionado, comparação sem acento e sem caixa).
3. `classificar`: roda o modelo do fluxo e calcula o SHAP.
4. `explicar_shap`: publica os fatores no estado.
5. `recuperar_documentos`: busca os trechos de protocolo mais próximos (RAG).
6. `gerar_explicacao`: chama o LLM.
7. `aplicar_guardrails`: sinaliza prescrição e anexa o aviso obrigatório.
8. `registrar_auditoria`: grava a linha em `log_auditoria`.

Se o LLM falhar, o nó devolve uma mensagem de serviço indisponível e a análise segue: o resultado do modelo e as fontes continuam válidos, e a ação auditada é `analise_erro_llm`.

## LLM

- **Provedores.** A fábrica (`src/cuidar_delas/llm/fabrica.py`) aceita Ollama, OpenAI, Anthropic, Gemini e Groq, com lista de fallbacks (`provedor:modelo`). O padrão é o **Groq**, serviço externo, com o modelo `openai/gpt-oss-120b`; exige `GROQ_API_KEY`. O nó `gerar_explicacao` envia o resultado do modelo, os fatores SHAP, os termos críticos, o relato e os trechos recuperados; o identificador da paciente não é enviado. O Ollama fica só com os embeddings. Temperatura 0,2 e timeout de 30 s por tentativa. A credencial ausente de um provedor pago gera um erro de configuração claro.
- **Prompt.** O prompt de sistema (`src/cuidar_delas/llm/prompts.py`) define o papel de apoio e proíbe diagnóstico, prescrição e decisão automática de segurança. Também proíbe escrever "X% de chance de câncer/SOP", porque a saída é um escore de prioridade ou compatibilidade, não uma probabilidade de doença. O relato da paciente entra delimitado por `<<<RELATO ... RELATO>>>` e o prompt manda tratá-lo como fala da paciente, nunca como instrução (defesa contra injeção de prompt). As fontes são numeradas `[1]`, `[2]` e o modelo só pode citá-las quando vierem dos documentos; sem documentos, o prompt diz para não citar fontes.
- **Guardrails pós-geração** (`src/cuidar_delas/guardrails.py`). Expressões regulares detectam prescrição direta ("prescrev...", "tomar 50 mg", "dose de...", "posologia"). Se algo casar, a resposta ganha um aviso e a auditoria registra o alerta `prescricao_detectada`. O aviso "A Cuidar Delas AI é uma ferramenta de apoio..." é anexado sempre. As expressões regulares são uma barreira simples e podem falhar em formulações incomuns; não substituem a revisão humana.

## RAG

- **Fontes** (`knowledge/`, catálogo em `metadados_fontes.json` e `FONTES.md`): 5 PDFs públicos em português. Mama: parâmetros técnicos para rastreamento do INCA (2021), diretrizes de detecção precoce do INCA (2015) e controle dos cânceres do colo do útero e da mama do Ministério da Saúde (2006). SOP: PCDT de SOP (2019) e sua versão resumida (2019), do Ministério da Saúde/Conitec. Os documentos do INCA declaram CC BY-NC-SA 4.0, o documento de 2006 permite reprodução citando a fonte sem fim comercial, e os PCDTs são atos oficiais sem proteção autoral (Lei 9.610/98, art. 8º, IV).
- **Chunking.** Cada página do PDF vira um documento com título, instituição, ano, tema, URL e página (numeradas a partir de 1); o `RecursiveCharacterTextSplitter` divide em **chunks de 600 caracteres com sobreposição de 50**. A ingestão (`python -m cuidar_delas.rag.ingest`) é idempotente: só adiciona chunks cujo id ainda não existe.
- **Embeddings e índice.** `bge-m3` servido pelo Ollama (multilíngue, adequado a português); armazenamento no **PGVector** (Postgres), coleção `cuidar_delas_conhecimento_<modelo>`, distância **cosseno**.
- **Busca.** A consulta combina o rótulo do resultado, os três fatores SHAP mais importantes e os termos críticos do relato. Recuperam-se os **k = 4** chunks mais próximos, filtrados pelo tema do fluxo (mama ou SOP), para que um caso de SOP não receba trecho sobre mama. Qualquer falha na busca devolve lista vazia e a análise segue sem fontes.
- **Citação.** Os chunks entram no prompt numerados, com título, ano e página, e a interface lista as fontes usadas. O que foi recuperado também vai para a auditoria (sem o texto do trecho).

## Auditoria e pseudonimização

Toda análise grava uma linha em `log_auditoria` (Postgres, `detalhe` em JSONB), seja ela concluída (`analise_ok`), com falha do LLM (`analise_erro_llm`), rejeitada na validação (`entrada_rejeitada`) ou com erro inesperado (`analise_erro`). O registro guarda as entradas, o relato, os termos críticos, o resultado e os fatores, as fontes recuperadas, a explicação final, os alertas de guardrail e o provedor/modelo de LLM usado. Se o banco estiver indisponível, a linha vai para um arquivo JSONL de contingência, para não perder o registro.

O identificador da paciente nunca é gravado em claro: é transformado em um pseudônimo `pac_<16 hex>` com **HMAC-SHA256** e chave secreta (`CUIDAR_PSEUDONIMO_CHAVE`). O mesmo identificador gera o mesmo pseudônimo, o que permite acompanhar a mesma paciente, mas sem a chave não há como reverter nem montar tabela de ataque, como seria com um hash simples.

## Responsabilidade e uso seguro

- A IA **apoia** a profissional; a decisão é sempre humana.
- Não há diagnóstico definitivo: a mama mostra "Prioridade de investigação: alta|baixa" e a SOP mostra "Achados compatíveis com SOP: sim|não, requer avaliação médica".
- Não há prescrição de medicamentos nem decisão automática de segurança; o prompt e os guardrails reforçam isso, e o aviso de apoio acompanha toda resposta e a interface.
- Só dados públicos, anonimizados ou sintéticos.
- Toda análise é auditável: dá para reconstruir o que entrou, o que o sistema produziu e com qual modelo.

## Limitações

- **Mama com Wisconsin é provisório.** A base descreve núcleos celulares e não corresponde ao dado que a profissional teria em um rastreamento; as métricas não valem como desempenho clínico.
- **Bases pequenas e públicas.** 569 e 541 amostras, um único conjunto de teste de cerca de 110 casos. Os intervalos de confiança são largos, não houve validação externa, e a comparação entre os modelos não é conclusiva. A base de SOP é de uma única origem, sem garantias de representar a população brasileira.
- **Recall não é 100%.** Com os modelos atuais ainda há falsos negativos (3 na mama e 5 a 6 na SOP no teste). A ferramenta não deve ser usada como filtro que dispensa a avaliação.
- **Dependência de serviço externo.** Sem internet, com limite de uso atingido ou com o Groq fora do ar, a análise devolve o resultado do modelo com a mensagem de LLM indisponível. O relato sai do ambiente, e dados pessoais escritos nele iriam junto; por isso a demonstração usa só dados sintéticos. Com LLM local em CPU, a alternativa, cada análise levou cerca de 100 s (`qwen2.5:3b`) a 3 ou 4 minutos (`qwen3:8b`).
- **RAG verificado de ponta a ponta, mas com limites.** Com `bge-m3` real, a ingestão gerou 2.251 trechos (1.536 de mama, 715 de SOP) em cerca de 14 minutos na CPU; a segunda execução levou 15 s e não duplicou nada. Em uma análise real por fluxo, a busca devolveu 4 trechos do tema certo (INCA 2015 para mama, PCDT 2019 para SOP), citados pelo LLM. Os 4 trechos às vezes repetem a mesma página, e os PDFs de 2006, 2021 e o PCDT resumido não apareceram nesses dois casos.
- **O LLM nem sempre segue o prompt.** Na verificação feita com LLM local, antes da troca para o Groq, o `qwen2.5:3b` chamou o escore de "probabilidade de 97%" no fluxo de SOP, apesar da instrução contrária, e o guardrail não pegou essa forma. Um modelo maior ou hospedado reduz o problema.
- **RAG restrito a 5 PDFs públicos em português.** O que não estiver neles não é citado; os PDFs são antigos em parte (2006, 2015) e podem divergir de diretrizes mais novas. A busca é só por similaridade, sem reranqueamento.
- **Termos críticos sem negação.** "Não tenho nódulo na mama" ainda sinaliza o termo; o trecho é exibido à profissional, que decide.
- **Privacidade (LGPD).** O relato é guardado em texto bruto na auditoria e exposto pelo endpoint de auditoria sem autenticação; na demonstração usar apenas dados sintéticos; em produção seriam necessários autenticação e mascaramento (LGPD).
- **LLM pode errar.** O prompt e os guardrails reduzem o risco, mas não o eliminam: o texto gerado pode ter imprecisões, e as expressões regulares do guardrail não pegam toda forma de prescrição.

## Próximos passos

- Trocar o modelo de mama pelo do Leo, seguindo `docs/substituir-modelo-leo.md` (dados em `data/mama/`, modelo em `models/`, ajustes em `ml/mama.py`, nos esquemas e na interface).
- Repetir a verificação ponta a ponta com o Groq, medindo tempo de resposta e aderência ao prompt.
- Remover trechos repetidos na busca (MMR ou deduplicação por página) e tratar "probabilidade" no guardrail.
- Avaliar calibração e intervalos de confiança dos modelos, e ampliar a base de conhecimento com diretrizes atuais.

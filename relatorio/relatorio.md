# Cuidar Delas AI: relatório técnico

Tech Challenge Fase 5 (Hackathon IADT, POSTECH). Ferramenta de apoio à decisão clínica em saúde da mulher, com dois fluxos: diabetes mellitus gestacional (DMG) e síndrome dos ovários policísticos (SOP).

> A Cuidar Delas AI é uma ferramenta de apoio. Não faz diagnóstico, não prescreve e não substitui a decisão da profissional responsável.

## Problema

Profissionais de saúde da mulher precisam priorizar casos com pouco tempo e informação dispersa em exames, relatos e protocolos. O projeto ajuda em dois cenários:

- **DMG:** a partir de 15 dados da gestante conhecidos antes da triagem (idade, IMC pré-gestacional, histórico obstétrico, pré-natal, estado civil e raça autodeclarada), indica a **prioridade de triagem** (alta ou baixa) e o escore do modelo. A ferramenta nunca escreve que a gestante "tem" ou "não tem" diabetes, e a prioridade baixa vem com o aviso de que **não dispensa a triagem universal**.
- **SOP:** indica se os **achados são compatíveis com SOP** (sim ou não), sempre com a ressalva "requer avaliação médica".

Em cada análise a profissional recebe: o resultado do modelo, os fatores que mais pesaram (SHAP), os termos críticos encontrados no relato da paciente (texto ou áudio WAV via Azure, opcional), uma explicação em linguagem natural com fontes citadas de documentos públicos (Ministério da Saúde) e o aviso de apoio à decisão. Tudo fica registrado em auditoria.

### Continuidade das fases

O projeto reaproveita o que cada fase entregou, reescrito para este cenário (nenhum código foi copiado de outro projeto do grupo):

| Fase | O que veio |
|---|---|
| 1 | Métricas além da acurácia e a discussão de falso negativo contra falso positivo (notebooks e `*_metrics.json`) |
| 2 | Variáveis clínicas com faixa e tipo, modelos de DMG e de SOP com SHAP, carga de modelos em joblib, API FastAPI por versão, fábrica de provedores de LLM, logs estruturados, métricas Prometheus, CI |
| 3 | Grafo LangGraph, RAG com PGVector e embeddings `bge-m3`, loaders de PDF com fonte e página, bloqueio de prescrição direta, tabela `log_auditoria`, Docker Compose |
| 4 | Normalização de texto sem acento, termos críticos em YAML versionado, pseudonimização do identificador, transcrição de áudio WAV via Azure (opcional) |
| 5 | Os dois fluxos de ponta a ponta no mesmo grafo, interface Streamlit, saída em linguagem de apoio, base de conhecimento em português, execução com um comando |

O mapeamento arquivo a arquivo está em `docs/continuidade-fases.md`.

## Dados

| | DMG | SOP |
|---|---|---|
| Base | CDC / NCHS, *Natality 2023* (certidões de nascimento dos EUA), arquivo público de largura fixa | PCOS (Kaggle, `prasoonkottarathil/polycystic-ovary-syndrome-pcos`), planilha `Full_new` |
| Amostras | 197.221 nascimentos (amostra sistemática de 1 a cada 18 linhas do arquivo de ≈ 3,6 milhões, sem diabetes pré-gestacional) | 541 pacientes |
| Variáveis usadas | 15 conhecidas antes da triagem de DMG (24ª a 28ª semana) | 20 variáveis clínicas e de ultrassom (as mesmas da Fase 2) |
| Classe positiva | 8,29% (DMG diagnosticado, `RF_GDIAB`) | 32,7% (177 pacientes com SOP) |
| Licença | Arquivo de uso público do governo dos EUA, sem cadastro e sem cláusula de licença no guia; não versionado (≈ 4,9 GB, baixado por `scripts/baixar_dmg.py`) | CC BY-NC-SA 4.0 (conferida na API pública do Kaggle): uso acadêmico, não comercial, com atribuição |

Os dois conjuntos são públicos e anonimizados, sem identificadores de pacientes. O recorte da SOP (`data/sop/pcos.csv`) está versionado com a mesma licença; o script `scripts/baixar_sop.py` o regenera por download anônimo. O dado do CDC fica fora do repositório (`data/dmg/`, ignorado pelo git), com origem, licença e limites em `data/dmg/README.md`.

**O fluxo de DMG vem do estudo do Leo** (`notebooks/01_dmg_eda_modelos.ipynb`) e substituiu o classificador provisório de mama (Random Forest no Wisconsin), que não representava um fluxo clínico real. Os dados são dos EUA, de 2023, e o rótulo é o diagnóstico registrado na certidão de nascimento, sujeito a subnotificação; o modelo não foi validado na população brasileira.

### EDA e preparação

As análises estão em `notebooks/01_dmg_eda_modelos.ipynb` e `notebooks/02_sop_eda_modelos.ipynb`. O treino final do DMG é reproduzido por `scripts/treinar_dmg.py`, com as decisões do estudo.

- **Desbalanceamento forte no DMG** (8,3% de positivos) e moderado na SOP (33%). Por isso o split e a validação cruzada são estratificados, a regressão logística e o Random Forest usam pesos de classe, e a métrica central é o recall da classe positiva.
- **DMG, população e amostra:** exclui quem já tinha diabetes pré-gestacional (o diagnóstico de DMG não se aplica) e quem tem o alvo desconhecido. Lê 1 a cada 18 linhas ao longo do arquivo todo, porque as primeiras 200 mil linhas são ordenadas por local e não representam o país.
- **DMG, auditoria de vazamento (Seção 4.9 do notebook):** só entram variáveis que existem **antes** da triagem. Ficam de fora o que só existe no parto (peso do bebê, idade gestacional ao parto, eclâmpsia) e o que é efeito do diabetes ou do seu manejo (ganho de peso, número de consultas, hipertensão gestacional). Um experimento de controle do notebook (execução de referência) mostra que incluí-las elevaria o ROC-AUC de ≈ 0,70 para ≈ 0,73 a 0,75: ganho artificial, que o modelo final não usa. Pares de variáveis muito correlacionados foram reduzidos antes da seleção das 15 melhores.
- **DMG, ausentes e pré-natal:** a falta de pré-natal vira uma variável própria (`sem_prenatal`) e o mês de início fica ausente nesse caso. Os ausentes (IMC, mês do pré-natal e outros) são imputados dentro do pipeline: **mediana** nas numéricas e **moda** nas binárias, o que evita vazamento entre as dobras da validação cruzada.
- **SOP:** `Cycle(R/I)` vem como 2 (regular) e 4 (irregular), com um valor 5; o treino converte para 1 = irregular. A coluna `AMH(ng/mL)` traz um valor textual inválido, convertido em ausente. Há 3 valores ausentes no total (AMH, estado civil e consumo de fast food, um de cada), imputados pela **mediana dentro do pipeline**.
- **Separação:** 80% treino e 20% teste estratificados (`random_state=42`); o teste só é usado para relatar métricas, nunca para escolher o modelo.
- **Escala:** `StandardScaler` nas numéricas da regressão logística; o Random Forest não precisa dela.

## Modelos e métricas

Dois modelos por fluxo: **Regressão Logística** e **Random Forest**.

- **SOP:** regressão logística com `max_iter=1000` e escala, e Random Forest com 300 árvores e `class_weight="balanced"`. O vencedor é o de maior **recall da classe positiva na validação cruzada estratificada de 5 dobras**, calculada só no treino.
- **DMG:** os hiperparâmetros vêm da busca por algoritmo genético do notebook (regressão logística com `C = 0,001` e peso da classe positiva 1,25 vezes o balanceado; Random Forest com 150 árvores, profundidade 6 e folha mínima de 400). O vencedor é o de maior **score do notebook na validação cruzada** (0,40·recall + 0,25·ROC-AUC + 0,20·F1 + 0,15·precisão − 2·gap de overfitting): regressão logística, com 0,536 contra 0,495 do Random Forest. Esse score pesa mais o recall, mas penaliza overfitting, que no Random Forest é maior (gap de 0,005 contra 0,0002).

Os números abaixo vêm de `models/dmg_metrics.json` e `models/sop_metrics.json`.

### DMG (classe positiva: prioridade de triagem alta)

| Modelo | Recall (CV) | F1 (CV) | Recall (teste) | Precisão (teste) | F1 (teste) | Acurácia (teste) |
|---|---|---|---|---|---|---|
| **Regressão Logística (vencedor)** | **0,749** | 0,217 | 0,749 | 0,127 | 0,217 | 0,552 |
| Random Forest | 0,658 | 0,231 | 0,664 | 0,139 | 0,230 | 0,631 |

O ROC-AUC de teste é 0,698 na regressão logística e 0,697 no Random Forest: os dois ordenam igualmente bem, e a diferença está só no ponto de operação. O conjunto de teste tem 39.445 gestantes, 3.269 com DMG. A regressão logística (limiar 0,5) acerta 2.448 delas e deixa passar 821; marca como prioridade alta 16.834 das 36.176 sem DMG. O Random Forest deixa passar 1.097 casos.

![Matriz de confusão da regressão logística, DMG](figuras/dmg_confusao_regressao_logistica.png){ width=48% }
![Matriz de confusão do Random Forest, DMG](figuras/dmg_confusao_random_forest.png){ width=48% }

**O que esses números significam na prática.** A acurácia de 0,55 e a precisão de 0,13 são o preço de procurar quase todos os casos: para cada 100 mil gestantes, cerca de 8.300 têm DMG, o modelo sinaliza ≈ 6.200 delas e deixa ≈ 2.100 sem prioridade, e sinaliza também ≈ 42.700 que não têm. Ou seja, ≈ 49% das gestantes recebem prioridade alta e há ≈ 7 alarmes falsos por caso certo. O modelo ordena uma fila; **não substitui** a triagem universal (teste de glicose na 24ª a 28ª semana).

**O recall não é igual para todas.** No conjunto de teste, o recall da regressão logística sobe com a idade (≈ 13% abaixo de 20 anos, 38% de 20 a 24, 59% de 25 a 29, 78% de 30 a 34, 92% de 35 a 39 e ≈ 100% com 40 anos ou mais) e com o IMC (≈ 13,5% abaixo de 18,5; 39% de 18,5 a 24,9; 70% de 25 a 29,9; 89% de 30 a 34,9; 99% de 35 a 39,9 e 100% com 40 ou mais). Por raça autodeclarada, vai de ≈ 66% (negra) e 69% (branca ou outras) a 79% (indígena, só 229 gestantes no teste), 80% (hispânica) e 98% (asiática). O modelo acha sobretudo quem já tem idade e IMC altos; gestantes jovens e magras com DMG tendem a passar sem prioridade. Isso é um limite do dado, e é a razão de a saída avisar que prioridade baixa não descarta o diagnóstico.

### SOP (classe positiva: achados compatíveis com SOP)

| Modelo | Recall (CV) | F1 (CV) | Recall (teste) | Precisão (teste) | F1 (teste) | Acurácia (teste) |
|---|---|---|---|---|---|---|
| Regressão Logística | 0,823 | 0,836 | 0,861 | 0,861 | 0,861 | 0,908 |
| **Random Forest (vencedor)** | **0,837** | 0,846 | 0,833 | 0,882 | 0,857 | 0,908 |

Na SOP, a diferença entre os modelos é pequena. A regressão logística tem recall de teste maior (0,861 contra 0,833), mas o critério de escolha foi a validação cruzada, que usa mais dados e é menos sensível ao acaso de um único conjunto de teste. O conjunto de teste da SOP é pequeno (109 casos); a partir dos recalls, isso equivale a 5 (regressão logística) ou 6 (Random Forest) falsos negativos em 36 positivos. Uma diferença de um ou dois casos muda o recall em vários pontos percentuais, então a comparação não é conclusiva. No DMG o conjunto de teste é grande, e a escolha da regressão logística se apoia no maior recall e no menor overfitting, não na precisão.

![Matriz de confusão do Random Forest, SOP](figuras/sop_confusao_random_forest.png){ width=48% }

### Por que o recall da classe positiva é a métrica central

A acurácia esconde o erro que mais importa. O custo dos dois tipos de erro é assimétrico:

- **DMG.** Um falso negativo é uma gestante com DMG que recebe "prioridade baixa": pode ficar sem acompanhamento precoce e sem a triagem antecipada, e o diabetes sem tratamento aumenta o risco de macrossomia, cesárea e pré-eclâmpsia. Um falso positivo recebe "prioridade alta" e o teste de glicose mostra que não era DMG: custa um exame antecipado e alguma ansiedade, e a profissional revisa o caso. Como a triagem universal continua valendo para todas, o custo do falso positivo é baixo e o do falso negativo é o que o modelo precisa evitar.
- **SOP.** Um falso negativo é uma paciente com achados compatíveis que recebe "não" e pode deixar de ser avaliada, atrasando o cuidado. Um falso positivo gera uma consulta ou exame que descarta a hipótese.

Nos dois fluxos o falso negativo é o erro caro, então otimizamos pelo recall. A precisão, o F1 e o ROC-AUC acompanham como métricas secundárias, para não aceitar um modelo que marque todo mundo como positivo. No DMG isso já é quase o que acontece (49% sinalizadas), e o relatório diz isso abertamente em vez de esconder atrás do recall.

### Explicabilidade (SHAP)

Cada resposta traz os fatores que mais pesaram, calculados com SHAP sobre a probabilidade da classe positiva (explicação local, com um fundo de 50 amostras de treino). A contribuição positiva aumenta a probabilidade. Esses fatores aparecem na interface e entram no prompt do LLM. Os gráficos abaixo mostram a importância global (média do valor absoluto da contribuição) em casos do conjunto de teste. No DMG pesam sobretudo o **IMC pré-gestacional** e a **idade da mãe**, seguidos da raça autodeclarada (asiática, hispânica e negra) e de não ter feito pré-natal. A raça entra como marcador estatístico de risco populacional, não como causa, e o prompt manda o LLM dizer isso.

![Importância global SHAP, DMG](figuras/dmg_shap_global.png){ width=48% }
![Importância global SHAP, SOP](figuras/sop_shap_global.png){ width=48% }

## Orquestração

A análise é um grafo LangGraph (`src/cuidar_delas/grafo.py`) executado uma vez por análise. Os nós, em ordem:

1. `validar_entrada`: confere o fluxo e os campos (faixa e tipo). Se houver erro, o grafo salta direto para a auditoria e a análise é rejeitada (422).
2. `analisar_relato`: detecta termos críticos no relato (YAML versionado, comparação sem acento e sem caixa).
3. `classificar`: roda o modelo do fluxo e calcula o SHAP (no DMG, a validação também confere que há no máximo uma categoria de raça e que o medicamento de fertilidade só vale com tratamento de infertilidade).
4. `explicar_shap`: publica os fatores no estado.
5. `recuperar_documentos`: busca os trechos de protocolo mais próximos (RAG).
6. `gerar_explicacao`: chama o LLM.
7. `aplicar_guardrails`: sinaliza prescrição e anexa o aviso obrigatório.
8. `registrar_auditoria`: grava a linha em `log_auditoria`.

Se o LLM falhar, o nó devolve uma mensagem de serviço indisponível e a análise segue: o resultado do modelo e as fontes continuam válidos, e a ação auditada é `analise_erro_llm`.

## LLM

- **Provedores.** A fábrica (`src/cuidar_delas/llm/fabrica.py`) aceita Ollama, OpenAI, Anthropic, Gemini e Groq, com lista de fallbacks (`provedor:modelo`). O padrão é **Ollama local** com `qwen2.5:3b`, que não exige chave paga. Temperatura 0,2 e timeout de 120 s. A credencial ausente de um provedor pago gera um erro de configuração claro.
- **Prompt.** O prompt de sistema (`src/cuidar_delas/llm/prompts.py`) define o papel de apoio e proíbe diagnóstico, prescrição e decisão automática de segurança. Também proíbe escrever "X% de chance de diabetes gestacional/SOP", porque a saída é um escore de prioridade ou compatibilidade, não uma probabilidade de doença; no DMG o prompt acrescenta que prioridade baixa não descarta o diagnóstico nem dispensa a triagem universal. O relato da paciente entra delimitado por `<<<RELATO ... RELATO>>>` e o prompt manda tratá-lo como fala da paciente, nunca como instrução (defesa contra injeção de prompt). As fontes são numeradas `[1]`, `[2]` e o modelo só pode citá-las quando vierem dos documentos; sem documentos, o prompt diz para não citar fontes.
- **Guardrails pós-geração** (`src/cuidar_delas/guardrails.py`). Expressões regulares detectam prescrição direta ("prescrev...", "tomar 50 mg", "dose de...", "posologia") e condutas com medicamentos do cenário de DMG (insulina, glibenclamida, antidiabéticos e hipoglicemiantes, como em "iniciar insulina"). Se algo casar, a resposta ganha um aviso e a auditoria registra o alerta `prescricao_detectada`. O aviso "A Cuidar Delas AI é uma ferramenta de apoio..." é anexado sempre. As expressões regulares são uma barreira simples e podem falhar em formulações incomuns; não substituem a revisão humana.

## RAG

- **Fontes** (`knowledge/`, catálogo em `metadados_fontes.json` e `FONTES.md`): 4 PDFs públicos em português. DMG: "Gestação de alto risco: manual técnico" (Ministério da Saúde, 2012, 5ª edição) e "Protocolos da Atenção Básica: saúde das mulheres" (Ministério da Saúde e Instituto Sírio-Libanês, 2016). SOP: PCDT de SOP (2019) e sua versão resumida (2019), do Ministério da Saúde/Conitec. O manual de 2012 permite reprodução citando a fonte, sem fim comercial; o de 2016 é CC BY-NC-SA 4.0; e os PCDTs são atos oficiais sem proteção autoral (Lei 9.610/98, art. 8º, IV). O documento da OPAS específico de DMG ficou de fora porque declara "todos os direitos reservados". Os dois documentos de DMG são **gerais**: o diabetes gestacional aparece em capítulos e tabelas deles, e a busca por similaridade escolhe os trechos.
- **Chunking.** Cada página do PDF vira um documento com título, instituição, ano, tema, URL e página (numeradas a partir de 1); o `RecursiveCharacterTextSplitter` divide em **chunks de 600 caracteres com sobreposição de 50**. A ingestão (`python -m cuidar_delas.rag.ingest`) é idempotente: só adiciona chunks cujo id ainda não existe.
- **Embeddings e índice.** `bge-m3` servido pelo Ollama (multilíngue, adequado a português); armazenamento no **PGVector** (Postgres), coleção `cuidar_delas_conhecimento_<modelo>`, distância **cosseno**.
- **Busca.** A consulta combina o rótulo do resultado, os três fatores SHAP mais importantes e os termos críticos do relato. Recuperam-se os **k = 4** chunks mais próximos, filtrados pelo tema do fluxo (DMG ou SOP), para que um caso de SOP não receba trecho sobre diabetes gestacional. Qualquer falha na busca devolve lista vazia e a análise segue sem fontes.
- **Contagem após a troca de fontes.** O loader de PDFs produz **2.388 trechos de DMG** (508 páginas) e **715 de SOP**. Esses números vêm da contagem do loader; a ingestão com o `bge-m3` real e a busca ponta a ponta **não foram repetidas** para o DMG nesta troca de modelo (a verificação ponta a ponta descrita em "Limitações" foi feita antes, com os documentos de mama e SOP).
- **Citação.** Os chunks entram no prompt numerados, com título, ano e página, e a interface lista as fontes usadas. O que foi recuperado também vai para a auditoria (sem o texto do trecho).

## Auditoria e pseudonimização

Toda análise grava uma linha em `log_auditoria` (Postgres, `detalhe` em JSONB), seja ela concluída (`analise_ok`), com falha do LLM (`analise_erro_llm`), rejeitada na validação (`entrada_rejeitada`) ou com erro inesperado (`analise_erro`). O registro guarda as entradas, o relato, os termos críticos, o resultado e os fatores, as fontes recuperadas, a explicação final, os alertas de guardrail e o provedor/modelo de LLM usado. Se o banco estiver indisponível, a linha vai para um arquivo JSONL de contingência, para não perder o registro.

O identificador da paciente nunca é gravado em claro: é transformado em um pseudônimo `pac_<16 hex>` com **HMAC-SHA256** e chave secreta (`CUIDAR_PSEUDONIMO_CHAVE`). O mesmo identificador gera o mesmo pseudônimo, o que permite acompanhar a mesma paciente, mas sem a chave não há como reverter nem montar tabela de ataque, como seria com um hash simples.

## Responsabilidade e uso seguro

- A IA **apoia** a profissional; a decisão é sempre humana.
- Não há diagnóstico definitivo: o DMG mostra "Prioridade de triagem de diabetes gestacional: alta|baixa" (a baixa vem com "não dispensa a triagem universal") e a SOP mostra "Achados compatíveis com SOP: sim|não, requer avaliação médica".
- Não há prescrição de medicamentos nem decisão automática de segurança; o prompt e os guardrails reforçam isso, e o aviso de apoio acompanha toda resposta e a interface.
- Só dados públicos, anonimizados ou sintéticos.
- Toda análise é auditável: dá para reconstruir o que entrou, o que o sistema produziu e com qual modelo.

## Limitações

- **Poder preditivo modesto no DMG.** ROC-AUC ≈ 0,70. No teste, o recall é 0,75 e a precisão é 0,13: cerca de metade das gestantes é sinalizada, ≈ 25% dos casos ficam sem prioridade e há ≈ 7 alarmes falsos por caso certo. O modelo ordena uma fila e não substitui a triagem universal. O recall depende muito da idade e do IMC (≈ 13% abaixo de 20 anos).
- **Raça como preditor.** O modelo usa raça autodeclarada porque a certidão de nascimento dos EUA a registra e ela carrega risco populacional (a asiática pesa mais, como nas diretrizes que usam cortes de IMC diferentes). Pode institucionalizar disparidades; o notebook recomenda testar uma versão sem essa variável antes de qualquer uso real.
- **Viés de detecção.** Quem não fez pré-natal tem DMG registrado menos vezes (2,9% contra 8,4%), porque o diagnóstico depende do teste de glicose. O modelo dá escore menor a quem não fez pré-natal, e isso nunca deve reduzir a vigilância de quem não tem acesso.
- **Dados dos EUA, de 2023.** O rótulo é o diagnóstico da certidão de nascimento, sem histórico familiar, DMG anterior nem glicemia. Não há validação externa nem para a população brasileira. Na SOP, são 541 amostras de uma única origem.
- **Bases públicas e um único conjunto de teste.** A SOP tem cerca de 110 casos no teste, com intervalos de confiança largos; o DMG tem um teste grande (39.445), mas é uma única amostra e um único split, sem validação externa.
- **Estudo e script não coincidem em tudo.** O script reproduz as métricas de teste dos gráficos do notebook (recall 0,75 e precisão 0,13 da regressão logística), mas algumas frases de "Leitura" e tabelas das Seções 10 a 13 do notebook ainda citam números de uma execução anterior (por exemplo, ROC-AUC de 0,701 e recall de 0,64). O arquivo `modelo_dmg_logreg.joblib` que veio com o estudo também vem dessa execução anterior (`C = 1`), por isso o `models/dmg.joblib` foi regenerado pelo script.
- **Recall não é 100%.** Há falsos negativos nos dois modelos (821 no DMG e 5 a 6 na SOP, no teste). A ferramenta não deve ser usada como filtro que dispensa a avaliação.
- **LLM local é lento.** Na verificação ponta a ponta feita localmente, com `qwen3:8b` em CPU, cada análise levou de 3 a 4 minutos; com o padrão do projeto (`qwen2.5:3b`), cerca de 100 s. O timeout de 120 s pode estourar em máquinas sem GPU; nesse caso a análise devolve o resultado do modelo com a mensagem de LLM indisponível.
- **RAG: verificação ponta a ponta anterior à troca de modelo.** Antes da troca, com `bge-m3` real, a ingestão levou cerca de 14 minutos na CPU (a segunda execução, 15 s, não duplicou nada) e, em uma análise por fluxo, a busca devolveu 4 trechos do tema certo, citados pelo LLM; os 4 trechos às vezes repetem a mesma página. Para o DMG, a ingestão e a busca com embeddings reais ainda precisam ser rodadas e conferidas (`docker compose run --rm api python -m cuidar_delas.rag.ingest`). Quem já tinha a coleção antiga no Postgres precisa apagá-la e reingerir: os trechos de mama continuam lá, sem serem buscados.
- **LLM pequeno nem sempre segue o prompt.** Na verificação anterior, o `qwen2.5:3b` chamou o escore de "probabilidade de 97%" no fluxo de SOP, apesar da instrução contrária, e o guardrail não pegou essa forma. Um modelo maior ou hospedado reduz o problema.
- **RAG restrito a 4 PDFs públicos em português.** O que não estiver neles não é citado; os documentos de DMG são gerais e de 2012 e 2016, e podem divergir de diretrizes mais novas. A busca é só por similaridade, sem reranqueamento.
- **Termos críticos sem negação.** "Não tive diabetes gestacional antes" ainda sinaliza o termo; o trecho é exibido à profissional, que decide.
- **Privacidade (LGPD).** O relato é guardado em texto bruto na auditoria e exposto pelo endpoint de auditoria sem autenticação; na demonstração usar apenas dados sintéticos; em produção seriam necessários autenticação e mascaramento (LGPD).
- **LLM pode errar.** O prompt e os guardrails reduzem o risco, mas não o eliminam: o texto gerado pode ter imprecisões, e as expressões regulares do guardrail não pegam toda forma de prescrição.

## Próximos passos

- Rodar a ingestão com o `bge-m3` real e conferir as fontes citadas nos dois fluxos, principalmente o DMG, cujos documentos são gerais.
- Testar o modelo de DMG sem a raça, medir a equidade por grupo de novo e, se possível, validar com dados brasileiros; atualizar as frases de "Leitura" do notebook para a execução final. O guia para trocar o modelo está em `docs/modelo-dmg.md`.
- Usar um LLM hospedado (por exemplo, via fallback `provedor:modelo`) na demonstração, para respostas em segundos em vez de minutos.
- Remover trechos repetidos na busca (MMR ou deduplicação por página) e tratar "probabilidade" no guardrail.
- Avaliar calibração e intervalos de confiança dos modelos, e ampliar a base de conhecimento com diretrizes atuais.

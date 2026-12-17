# Base de conhecimento (RAG)

PDFs públicos do Ministério da Saúde sobre gestação (diabetes gestacional) e SOP, usados para o LLM citar fontes.

- `metadados_fontes.json`: catálogo `{arquivo: {titulo, autor, instituicao, ano, tema, url, licenca}}`. Arquivo sem `tema` é ignorado na ingestão.
- `FONTES.md`: origem e licença de cada documento.
- Baixar os PDFs (valida `%PDF`): `uv run python scripts/baixar_conhecimento.py [--forcar]`
- Ingerir no PGVector (idempotente, precisa de Postgres e Ollama com `bge-m3`): `uv run python -m cuidar_delas.rag.ingest`

Para adicionar um documento: coloque o arquivo aqui e registre-o no catálogo com `tema` igual a `dmg` ou `sop`.

Atenção: a ingestão só adiciona. Para editar ou remover um arquivo (ou mudar seus metadados), apague a coleção (`obter_vectorstore(settings).delete_collection()`) e reingira. Ao trocar o fluxo de mama por DMG, quem já tinha a coleção antiga no Postgres precisa fazer isso uma vez: os trechos de mama continuam lá (com `tema` = `mama`) e nunca são buscados, mas ocupam espaço.

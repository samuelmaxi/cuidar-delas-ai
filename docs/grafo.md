# Grafo da análise (LangGraph)

Gerado por `construir_grafo(deps).get_graph().draw_mermaid()`.

```mermaid
---
config:
  flowchart:
    curve: linear
---
graph TD;
	__start__([<p>__start__</p>]):::first
	validar_entrada(validar_entrada)
	analisar_relato(analisar_relato)
	classificar(classificar)
	explicar_shap(explicar_shap)
	recuperar_documentos(recuperar_documentos)
	gerar_explicacao(gerar_explicacao)
	aplicar_guardrails(aplicar_guardrails)
	registrar_auditoria(registrar_auditoria)
	__end__([<p>__end__</p>]):::last
	__start__ --> validar_entrada;
	analisar_relato --> classificar;
	aplicar_guardrails --> registrar_auditoria;
	classificar --> explicar_shap;
	explicar_shap --> recuperar_documentos;
	gerar_explicacao --> aplicar_guardrails;
	recuperar_documentos --> gerar_explicacao;
	validar_entrada -.-> analisar_relato;
	validar_entrada -.-> registrar_auditoria;
	registrar_auditoria --> __end__;
	classDef default fill:#f2f0ff,line-height:1.2
	classDef first fill-opacity:0
	classDef last fill:#bfb6fc
```

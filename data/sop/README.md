# Dados de SOP

- Fonte: Kaggle, `prasoonkottarathil/polycystic-ovary-syndrome-pcos` (autor: Prasoon Kottarathil), arquivo `PCOS_data_without_infertility.xlsx`, planilha `Full_new`. 541 pacientes, 177 com SOP.
- **Licença: CC BY-NC-SA 4.0** (conferida na API pública do Kaggle). Permite redistribuir com atribuição, uso não comercial e mesma licença. Por isso `pcos.csv` (20 features + alvo, colunas originais) está versionado; ele é um recorte do arquivo original e mantém a mesma licença. Uso restrito a fins acadêmicos/não comerciais.
- Regerar: `uv run python scripts/baixar_sop.py` (download anônimo via `kagglehub`, sem credenciais).
- Alvo: `PCOS (Y/N)`. `Cycle(R/I)` vem como 2 (regular) e 4 (irregular), com um 5; o treino converte para `1 = irregular`. A coluna `AMH(ng/mL)` traz um valor textual inválido, coagido a NaN e imputado pela mediana no pipeline.
- Dados públicos e anonimizados, sem identificadores de pacientes.

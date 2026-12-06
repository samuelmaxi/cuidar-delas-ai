"""Interface Streamlit da Cuidar Delas AI. Executar: streamlit run ui/app.py"""

import html
import sys
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st
from dotenv import load_dotenv

sys.path.insert(0, str(Path(__file__).parent))  # cliente.py mora ao lado, fora do pacote

from cliente import ClienteAPI, ErroAPI

from cuidar_delas.core.config import get_settings
from cuidar_delas.guardrails import DISCLAIMER

FLUXOS = {"Câncer de mama — prioridade de investigação": "mama",
          "SOP — achados compatíveis": "sop"}
CORES_SEV = {"alta": "#C0392B", "media": "#D68910", "baixa": "#7F8C8D"}
ROTULOS_SEV = {"alta": "alta", "media": "média", "baixa": "baixa"}
AJUDA_ESCORE = "Pontuação do modelo para priorização — não é a probabilidade de doença."


def _chave(fluxo: str, nome: str) -> str:
    return f"{fluxo}__{nome}"


def _aplicar_exemplo(fluxo: str, features: list[dict], exemplo: dict):
    for f in features:
        v = exemplo[f["nome"]]
        st.session_state[_chave(fluxo, f["nome"])] = bool(v) if f["tipo"] == "bool" else (
            int(v) if f["tipo"] == "int" else float(v))


def _transcrever(cliente, arquivo):
    try:
        st.session_state["relato"] = cliente.transcrever(arquivo)
        st.session_state.pop("erro_transcricao", None)
    except ErroAPI as e:
        st.session_state["erro_transcricao"] = e.mensagem


def _formulario(fluxo: str, features: list[dict]) -> dict:
    dados, cols = {}, st.columns(2)
    for i, f in enumerate(features):
        k, col = _chave(fluxo, f["nome"]), cols[i % 2]
        if f["tipo"] == "bool":
            dados[f["nome"]] = col.checkbox(f["label"], key=k)
        elif f["tipo"] == "int":
            dados[f["nome"]] = col.number_input(
                f["label"], min_value=int(f["minimo"]), max_value=int(f["maximo"]), step=1, key=k)
        else:
            dados[f["nome"]] = col.number_input(
                f["label"], min_value=float(f["minimo"]), max_value=float(f["maximo"]),
                format="%.5g", key=k)
    return dados


def _grafico_fatores(fatores: list[dict]):
    df = pd.DataFrame(fatores)
    df = df.reindex(df["contribuicao"].abs().sort_values(ascending=False).index)
    df["efeito"] = df["contribuicao"].map(lambda c: "aumenta" if c >= 0 else "diminui")
    df["descricao"] = df["label"] + " = " + df["valor"].map(lambda v: f"{v:g}")
    return alt.Chart(df).mark_bar().encode(
        x=alt.X("contribuicao:Q", title="Contribuição para o escore"),
        y=alt.Y("descricao:N", sort=df["descricao"].tolist(),
                title=None),
        color=alt.Color("efeito:N", title="Efeito", scale=alt.Scale(
            domain=["aumenta", "diminui"], range=["#C0392B", "#2E86C1"])),
        tooltip=["descricao", alt.Tooltip("contribuicao:Q", format=".3f"), "efeito"],
    )


def _chip(t: dict) -> str:
    sev = t.get("severidade", "baixa")
    cor = CORES_SEV.get(sev, CORES_SEV["baixa"])
    return (f"<span style='background:{cor};color:#fff;border-radius:12px;padding:2px 10px;"
            f"margin:2px 4px 2px 0;display:inline-block;font-size:0.85rem'>"
            f"{html.escape(str(t['nome']))} · {ROTULOS_SEV.get(sev, sev)}</span>")


def _mostrar_resultado(r: dict):
    st.divider()
    c1, c2 = st.columns(2)
    c1.metric("Resultado do modelo", r["rotulo"])
    c2.metric("Escore do modelo", f"{r['probabilidade']:.1%}", help=AJUDA_ESCORE)
    if r.get("erro"):
        st.warning(f"{r['erro']}. O resultado do modelo acima continua válido.")
    st.subheader("Fatores que mais influenciaram")
    if r["fatores"]:
        st.altair_chart(_grafico_fatores(r["fatores"]), width="stretch")
        st.caption("Vermelho aumenta o escore; azul diminui (valores SHAP).")
    st.subheader("Termos críticos no relato")
    if r["termos"]:
        st.markdown("".join(_chip(t) for t in r["termos"]), unsafe_allow_html=True)
        for t in r["termos"]:
            st.caption(f"**{t['nome']}**: “{t['trecho']}”")
    else:
        st.caption("Nenhum termo crítico identificado.")
    st.subheader("Explicação")
    for a in r["alertas_guardrail"]:
        st.warning(a)
    st.write(r["explicacao"])
    st.subheader("Fontes")
    for f in r["fontes"] or []:
        pag = f" — p. {f['pagina']}" if f.get("pagina") is not None else ""
        titulo = f.get("titulo") or f.get("arquivo") or "Fonte"
        with st.expander(f"[{f['n']}] {titulo} ({f.get('ano') or 's/d'}){pag}"):
            st.write(f["trecho"])
    if not r["fontes"]:
        st.caption("Nenhuma fonte citada.")
    st.caption(f"ID da análise: {r['analise_id']}")
    st.info(DISCLAIMER, icon="⚕️")


def _aba_analise(cliente, transcricao: bool):
    nome = st.radio("Fluxo", list(FLUXOS), horizontal=True)
    fluxo = FLUXOS[nome]
    try:
        info = cliente.features(fluxo)
    except ErroAPI as e:
        st.error(e.mensagem)
        return
    features, exemplos = info["features"], info["exemplos"]
    if _chave(fluxo, features[0]["nome"]) not in st.session_state:
        _aplicar_exemplo(fluxo, features, next(iter(exemplos.values())))

    st.markdown("**Exemplos prontos**")
    for col, (nome_ex, ex) in zip(st.columns(len(exemplos)), exemplos.items(), strict=False):
        col.button(nome_ex.replace("_", " ").capitalize(), key=f"ex_{fluxo}_{nome_ex}",
                   on_click=_aplicar_exemplo, args=(fluxo, features, ex), width="stretch")

    dados = _formulario(fluxo, features)
    identificador = st.text_input("Identificador da paciente (opcional)",
                                  help="É pseudonimizado antes de ser gravado na auditoria.")
    relato = st.text_area("Relato clínico (opcional)", key="relato", height=120)
    if transcricao:
        audio = st.file_uploader("Ou envie um áudio do relato", type=["wav", "mp3", "ogg"])
        if audio:
            st.button("Transcrever áudio", on_click=_transcrever, args=(cliente, audio))
        if "erro_transcricao" in st.session_state:
            st.error(st.session_state["erro_transcricao"])

    if st.button("Analisar", type="primary"):
        st.session_state.pop("resultado", None)
        st.session_state.pop("erro_analise", None)
        with st.status("Analisando…", expanded=True) as status:
            try:
                st.write("Validando dados e executando o modelo…")
                st.session_state["resultado"] = (fluxo, cliente.analisar(
                    fluxo, dados, relato, identificador))
                status.update(label="Análise concluída", state="complete")
            except ErroAPI as e:
                status.update(label="Falha na análise", state="error")
                st.session_state["erro_analise"] = (fluxo, e.mensagem)
            else:
                st.session_state.pop("erro_analise", None)
    # resultado/erro só valem para o fluxo em que foram gerados
    f_erro, msg = st.session_state.get("erro_analise", (None, None))
    if f_erro == fluxo:
        st.error(msg)
    f_res, res = st.session_state.get("resultado", (None, None))
    if f_res == fluxo:
        _mostrar_resultado(res)


def _aba_auditoria(cliente):
    if st.button("Atualizar"):
        st.rerun()
    try:
        linhas = cliente.auditoria(50)
    except ErroAPI as e:
        st.error(e.mensagem)
        return
    st.dataframe(pd.DataFrame(linhas), width="stretch", hide_index=True)


def main():
    load_dotenv()
    st.set_page_config(page_title="Cuidar Delas AI", page_icon="🩺", layout="wide")
    st.title("Cuidar Delas AI")
    st.info(DISCLAIMER, icon="⚕️")
    cliente = ClienteAPI(get_settings().api_url)
    try:
        transcricao = bool(cliente.saude().get("transcricao"))
    except ErroAPI as e:
        st.error(e.mensagem)
        return
    aba1, aba2 = st.tabs(["Análise", "Auditoria"])
    with aba1:
        _aba_analise(cliente, transcricao)
    with aba2:
        _aba_auditoria(cliente)


main()

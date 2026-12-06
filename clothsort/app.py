# app.py - aplicacao web ClothSort (correr com: streamlit run app.py)
import os
import time

import pandas as pd
import streamlit as st
from PIL import Image, UnidentifiedImageError

import prever

NOMES = {
    "Tshirts": "T-shirt",
    "Shirts": "Camisa",
    "Jeans": "Calças de ganga",
    "Casual Shoes": "Calçado casual",
    "Socks": "Meias",
}
LIMIAR = 0.60  # abaixo disto a aplicacao avisa que tem duvidas

st.set_page_config(page_title="ClothSort", page_icon="👕")


@st.cache_resource(show_spinner="A carregar o modelo...")
def obter_modelo():
    caminho_modelo = os.path.join(prever.PASTA, "clothsort.keras")
    caminho_classes = os.path.join(prever.PASTA, "classes.json")
    if not (os.path.exists(caminho_modelo) and os.path.exists(caminho_classes)):
        return None, None, None, None, None
    return prever.carregar()


modelo, classes, lado, R, limiar_dist = obter_modelo()

if "historico" not in st.session_state:
    st.session_state.historico = []

st.title("👕 ClothSort")
if classes:
    lista_classes = ", ".join(NOMES.get(x, x) for x in classes)
    st.caption(f"Triagem automática de roupa para doação · Classes: {lista_classes}")
else:
    st.warning(
        "Ainda não foram encontrados `modelo/clothsort.keras` e `modelo/classes.json`. "
        "Coloca esses ficheiros na pasta `modelo/` e reinicia a app para ativar as previsões."
    )

with st.container(border=True):
    modo = st.radio("Origem da imagem", ["Ficheiro", "Câmara"], horizontal=True)
    if modo == "Ficheiro":
        ficheiros = st.file_uploader(
            "Escolhe uma ou várias imagens",
            type=["jpg", "jpeg", "png", "webp"],
            accept_multiple_files=True,
        )
    else:
        foto = st.camera_input("Tira uma fotografia à peça, de preferência com fundo claro")
        ficheiros = [foto] if foto else []

for f in ficheiros or []:
    try:
        imagem = Image.open(f)
    except (UnidentifiedImageError, OSError):
        st.error(f"Não foi possível ler {f.name}. Experimenta outra imagem.")
        continue

    lado_vis = lado if lado else 224
    img_prep = prever.preparar(imagem, lado_vis)

    with st.container(border=True):
        esq, dir_ = st.columns([1, 1.4])
        esq.image(img_prep, caption=f.name, use_container_width=True)

        if modelo is None:
            dir_.info("Imagem carregada e preparada. A aguardar `modelo/clothsort.keras`.")
            continue

        inicio = time.time()
        prob, dist, estranha = prever.classificar(modelo, classes, lado, R, limiar_dist, imagem)
        ms = 1000 * (time.time() - inicio)

        ordem = sorted(prob, key=prob.get, reverse=True)
        top_classe = NOMES.get(ordem[0], ordem[0])
        top_prob = float(prob[ordem[0]])
        nao_reconhecida = estranha or top_prob < LIMIAR

        c1, c2 = dir_.columns(2)
        c1.metric("Classe prevista", "Não reconhecida" if nao_reconhecida else top_classe)
        c2.metric("Confiança", f"{top_prob:.1%}", f"{ms:.0f} ms")

        if nao_reconhecida:
            dir_.warning("Esta imagem não se parece com nenhuma peça que o modelo conhece.")

        for k in ordem:
            dir_.progress(min(max(float(prob[k]), 0.0), 1.0), text=f"{NOMES.get(k, k)}: {prob[k]:.1%}")

    registo = {
        "imagem": f.name,
        "classe": "Não reconhecida" if nao_reconhecida else top_classe,
        "confiança": f"{top_prob:.1%}",
    }
    if registo not in st.session_state.historico:
        st.session_state.historico.append(registo)

if st.session_state.historico:
    with st.container(border=True):
        st.subheader("Imagens testadas nesta sessão")
        st.dataframe(pd.DataFrame(st.session_state.historico), hide_index=True, use_container_width=True)
        if st.button("Limpar histórico"):
            st.session_state.historico = []
            st.rerun()

st.caption(
    "O modelo foi treinado com fotografias de catálogo (fundo branco). "
    "Em fotografias do dia a dia pode errar mais. As imagens não são guardadas."
)
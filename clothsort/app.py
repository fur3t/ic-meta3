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

st.set_page_config(
    page_title="ClothSort · Triagem de Roupa",
    page_icon="👕",
    layout="wide",
)

st.markdown(
    """
    <style>
        .block-container {
            padding-top: 1.8rem;
            padding-bottom: 2.2rem;
            max-width: 1020px;
        }
        .cloth-banner {
            background: linear-gradient(125deg, #0f172a 0%, #155e75 100%);
            color: #f8fafc;
            padding: 1.35rem 1.6rem;
            border-radius: 14px;
            margin-bottom: 1.1rem;
        }
        .cloth-tag {
            display: inline-block;
            font-size: 0.75rem;
            font-weight: 600;
            letter-spacing: 0.03em;
            color: #bae6fd;
            background: rgba(186, 230, 253, 0.14);
            border: 1px solid rgba(186, 230, 253, 0.28);
            border-radius: 999px;
            padding: 0.18rem 0.6rem;
            margin-bottom: 0.5rem;
        }
        .cloth-title {
            font-size: 1.85rem;
            font-weight: 700;
            margin: 0 0 0.25rem 0;
            line-height: 1.2;
        }
        .cloth-sub {
            color: #cbd5e1;
            font-size: 0.95rem;
            margin: 0 0 0.75rem 0;
        }
        .cloth-chips {
            display: flex;
            flex-wrap: wrap;
            gap: 0.35rem;
        }
        .cloth-chip {
            background: rgba(255, 255, 255, 0.11);
            color: #f1f5f9;
            font-size: 0.78rem;
            padding: 0.18rem 0.58rem;
            border-radius: 999px;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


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

lista_classes = (
    [NOMES.get(x, x) for x in classes]
    if classes
    else list(NOMES.values())
)
chips_html = "".join(f'<span class="cloth-chip">{c}</span>' for c in lista_classes)

st.markdown(
    f"""
    <div class="cloth-banner">
        <div class="cloth-tag">Classificação Inteligente · Doação Têxtil</div>
        <h1 class="cloth-title">👕 ClothSort</h1>
        <p class="cloth-sub">
            Identificação automática de peças de vestuário com aviso para imagens fora do catálogo.
        </p>
        <div class="cloth-chips">{chips_html}</div>
    </div>
    """,
    unsafe_allow_html=True,
)

if not classes:
    st.warning(
        "Ainda não foram encontrados `modelo/clothsort.keras` e `modelo/classes.json`. "
        "Coloca esses ficheiros na pasta `modelo/` e reinicia a app para ativar as previsões."
    )

with st.container(border=True):
    st.subheader("Origem da imagem")
    modo = st.radio(
        "Origem da imagem",
        ["Ficheiro", "Câmara"],
        horizontal=True,
        label_visibility="collapsed",
    )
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
        st.error(f"Não foi possível ler **{f.name}**. Experimenta outra imagem.")
        continue

    lado_vis = lado if lado else 224
    img_prep = prever.preparar(imagem, lado_vis)

    with st.container(border=True):
        esq, dir_ = st.columns([1, 1.45], gap="large")
        esq.image(
            img_prep,
            caption=f"{f.name} · {lado_vis}×{lado_vis} px",
            use_container_width=True,
        )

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
        c1.metric("Classe prevista", "Peça não reconhecida" if nao_reconhecida else top_classe)
        c2.metric("Confiança", f"{top_prob:.1%}", delta=f"{ms:.0f} ms", delta_color="off")

        if nao_reconhecida:
            dir_.warning("Esta imagem não se parece com nenhuma peça que o modelo conhece.")
        else:
            dir_.success(f"Identificada como **{top_classe}**.")

        for k in ordem:
            # so mostra as classes que nao aparecem como 0,0% (com 1 casa decimal,
            # tudo abaixo de 0,05% seria escrito como 0,0%)
            if prob[k] < 0.0005:
                continue
            dir_.progress(
                min(max(float(prob[k]), 0.0), 1.0),
                text=f"{NOMES.get(k, k)}: {prob[k]:.1%}",
            )

    registo = {
        "imagem": f.name,
        "classe": "Peça não reconhecida" if nao_reconhecida else top_classe,
        "confiança": f"{top_prob:.1%}",
        "tempo": f"{ms:.0f} ms",
    }
    # o Streamlit volta a correr o script a cada clique e o tempo muda sempre,
    # por isso a comparacao ignora o tempo (senao a mesma imagem repetia-se)
    chave = {k: v for k, v in registo.items() if k != "tempo"}
    ja_existe = any({k: v for k, v in r.items() if k != "tempo"} == chave
                    for r in st.session_state.historico)
    if not ja_existe:
        st.session_state.historico.append(registo)

if st.session_state.historico:
    with st.container(border=True):
        h_esq, h_dir = st.columns([4, 1])
        h_esq.subheader(f"Histórico da sessão ({len(st.session_state.historico)})")
        if h_dir.button("Limpar", use_container_width=True):
            st.session_state.historico = []
            st.rerun()
        st.dataframe(
            pd.DataFrame(st.session_state.historico),
            hide_index=True,
            use_container_width=True,
        )

st.caption(
    "O modelo foi treinado com fotografias de catálogo (fundo branco). "
    "Em fotografias do dia a dia pode errar mais. As imagens não são guardadas."
)
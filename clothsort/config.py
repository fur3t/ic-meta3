# configuracoes
import os

# paths
PASTA = os.path.dirname(os.path.abspath(__file__))
# archive.zip do Kaggle (nao incluido na entrega): por omissao, duas pastas acima
# de clothsort/; noutro sitio, basta alterar esta linha
ZIP_KAGGLE = os.path.join(PASTA, "..", "..", "archive.zip")
DADOS = os.path.join(PASTA, "dados")
IMAGENS = os.path.join(DADOS, "imagens")
RESULTADOS = os.path.join(PASTA, "resultados")
MODELO = os.path.join(PASTA, "modelo")
EXCEL = os.path.join(RESULTADOS, "resultados_meta3.xlsx")

for pasta in (DADOS, IMAGENS, RESULTADOS, MODELO):
    os.makedirs(pasta, exist_ok=True)
    
# valores da coluna articleType
CLASSES = ["Tshirts", "Shirts", "Jeans", "Casual Shoes", "Socks"]
LADO = 224 # nPixeis por lado da imagem
SEMENTE = 10 # reprodutibilidade

ORCAMENTO = 36 # treinos por metodo
EPOCAS_PESQUISA = 10 #epocas de cada treino durante a pesquisa
REPETICOES = 3 #sementes diferentes nos metodos estocasticos
import numpy as np
from tensorflow.keras.models import load_model
from PIL import Image
import os

# -------------------------------------------------------
# CARREGAR MODELO
# -------------------------------------------------------
modelo = load_model("modelo_digitos.keras")

# -------------------------------------------------------
# FUNÇÃO PARA PREVER O NÚMERO DE UMA IMAGEM
# -------------------------------------------------------
def prever_numero(caminho_imagem):
    img = Image.open(caminho_imagem).convert("L")  # grayscale
    img = img.resize((28, 28))

    img_array = np.array(img)

    # inverter caso fundo seja preto
    img_array = 255 - img_array

    img_array = img_array / 255.0
    img_array = img_array.reshape(1, 28, 28, 1)

    pred = modelo.predict(img_array)
    numero_predito = np.argmax(pred)

    return int(numero_predito)

# -------------------------------------------------------
# TESTE OPCIONAL (executado apenas se rodar este arquivo)
# -------------------------------------------------------
if __name__ == "__main__":
    caminho = input("Digite o caminho da imagem: ")

    if os.path.exists(caminho):
        resultado = prever_numero(caminho)
        print(f"Número reconhecido: {resultado}")
    else:
        print("Caminho inválido!")

import os
import numpy as np
from PIL import Image
from tensorflow.keras.models import load_model

# ==========================
# Carregar modelo uma única vez
# ==========================
print("🧠 Carregando modelo...")
modelo = load_model("modelo_cnn.keras")
print("Modelo carregado!\n")

# ==========================
# Função de previsão
# ==========================
def prever_numero(caminho_imagem):
    img = Image.open(caminho_imagem).convert("L")
    img = img.resize((28, 28))
    img = np.array(img)

    img = img.astype("float32") / 255.0
    img = img.reshape(1, 28, 28, 1)

    pred = modelo.predict(img, verbose=0)
    numero = np.argmax(pred)

    print(f"Número reconhecido: {numero}")
    return numero

# ==========================
# Sistema de pontuação
# ==========================
print("=== Sistema de Pontuação Automática ===")

rounds = int(input("Quantidade de rounds: "))
nome1 = input("Nome do atleta 1: ")
nome2 = input("Nome do atleta 2: ")

pontos1 = 0
pontos2 = 0

print("\n--- Iniciando a competição ---\n")

for r in range(1, rounds + 1):
    print(f"\nRound {r}")

    # ======= IMAGEM DO ATLETA 1 =======
    img1 = input(f"Caminho da imagem de pontuação de {nome1}: ")
    if os.path.exists(img1):
        print(f"Processando imagem do {nome1}...")
        pts1 = prever_numero(img1)
        pontos1 += pts1
    else:
        print("Imagem não encontrada. Pontos não contabilizados.")

    # ======= IMAGEM DO ATLETA 2 =======
    img2 = input(f"Caminho da imagem de pontuação de {nome2}: ")
    if os.path.exists(img2):
        print(f"Processando imagem do {nome2}...")
        pts2 = prever_numero(img2)
        pontos2 += pts2
    else:
        print("Imagem não encontrada. Pontos não contabilizados.")

# ==========================
# Resultado final
# ==========================
print("\n=== RESULTADO FINAL ===")
print(f"{nome1}: {pontos1} pontos")
print(f"{nome2}: {pontos2} pontos")

if pontos1 > pontos2:
    print(f"\n🏆 Vencedor: {nome1}!")
elif pontos2 > pontos1:
    print(f"\n🏆 Vencedor: {nome2}!")
else:
    print("\n🤝 Empate!")

import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense
from tensorflow.keras.callbacks import EarlyStopping

# -------------------------------------------------------
# CONFIGURAÇÕES DO DATASET
# -------------------------------------------------------
DATASET_PATH = "dataset"  # Pasta contendo subpastas 0,1,2,...9

gerador_treino = ImageDataGenerator(
    rescale=1./255,
    validation_split=0.2
)

treino = gerador_treino.flow_from_directory(
    DATASET_PATH,
    target_size=(28, 28),
    color_mode='grayscale',
    class_mode='categorical',
    batch_size=32,
    subset='training'
)

validacao = gerador_treino.flow_from_directory(
    DATASET_PATH,
    target_size=(28, 28),
    color_mode='grayscale',
    class_mode='categorical',
    batch_size=32,
    subset='validation'
)

# -------------------------------------------------------
# MODELO CNN
# -------------------------------------------------------
modelo = Sequential([
    Conv2D(32, (3, 3), activation='relu', input_shape=(28, 28, 1)),
    MaxPooling2D(2, 2),

    Conv2D(64, (3, 3), activation='relu'),
    MaxPooling2D(2, 2),

    Flatten(),

    Dense(128, activation='relu'),
    Dense(10, activation='softmax')
])

modelo.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

# Early stopping
early_stop = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)

# -------------------------------------------------------
# TREINAR MODELO
# -------------------------------------------------------
modelo.fit(
    treino,
    epochs=20,
    validation_data=validacao,
    callbacks=[early_stop]
)

# -------------------------------------------------------
# SALVAR MODELO
# -------------------------------------------------------
modelo.save("modelo_digitos.keras")
print("Modelo salvo como modelo_digitos.keras")

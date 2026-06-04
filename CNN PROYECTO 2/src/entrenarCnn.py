import tensorflow as tf
from tensorflow.keras import layers, models
import os

#conf gral

BATCH_SIZE = 16       # imgs que procesa la ram a la vez
IMG_SIZE = (96, 96)   # resoliucion optioizada, tamaño 
EPOCHS = 25           # epocas - limite 
DATASET_DIR = "dataset" 


# carga de datos y pipeline
print("Cargando imágenes de entrenamiento...")                                                  #A
train_dataset = tf.keras.utils.image_dataset_from_directory(  #80% entrenar y 20% validar
    DATASET_DIR,
    validation_split=0.2,
    subset="training",
    seed=123,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE
)

print("Cargando imágenes de validación...")
val_dataset = tf.keras.utils.image_dataset_from_directory(
    DATASET_DIR,
    validation_split=0.2,
    subset="validation",
    seed=123,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE
)

clases = train_dataset.class_names
print(f"\nClases detectadas para entrenar: {clases}")


# para no tener cuello botella

AUTOTUNE = tf.data.AUTOTUNE
train_dataset = train_dataset.cache().shuffle(1000).prefetch(buffer_size=AUTOTUNE)
val_dataset = val_dataset.cache().prefetch(buffer_size=AUTOTUNE)

# aumento de datos                                                 #B                 
data_augmentation = tf.keras.Sequential([
    layers.RandomFlip("horizontal", input_shape=(IMG_SIZE[0], IMG_SIZE[1], 3)),
    layers.RandomTranslation(height_factor=0.1, width_factor=0.1),              
    layers.RandomRotation(0.1),                                                 
    layers.RandomZoom(0.1),                                                     
    layers.RandomContrast(0.3),                                                 
    layers.RandomBrightness(0.3),                                               
])

# cerebro cnn
modelo = models.Sequential([
    data_augmentation,
    layers.Rescaling(1./255),
    layers.GaussianNoise(0.1), 
    
    # Capa 1
    layers.Conv2D(32, (3, 3), padding='same'), #pesos sinapticos, filtros de 3x3
    layers.LeakyReLU(alpha=0.1), 
    layers.MaxPooling2D((2, 2)),
    
    # Capa 2
    layers.Conv2D(64, (3, 3), padding='same'),
    layers.LeakyReLU(alpha=0.1),                #funcion de activacion
    layers.MaxPooling2D((2, 2)),
    
    # Capa 3
    layers.Conv2D(128, (3, 3), padding='same'), #buscar patrones
    layers.LeakyReLU(alpha=0.1),
    layers.MaxPooling2D((2, 2)),
    
    # FASE DE DECISIÓN
    layers.Flatten(),        # 1d aplana los datos 
    layers.Dense(128),       # capa de neuronas que empieza a razonar 
    layers.LeakyReLU(alpha=0.1), #activacion de 0.1
    layers.Dropout(0.5),  #Apaga neuronas al azar para evitar que la red haga "trampa"
    layers.Dense(len(clases), activation='softmax') # 5 neu/100%  y funcion activacion, se encarga de repartir el puntaje entre tus clases.
])



# compilar y entrenar
modelo.compile(optimizer='adam',
               loss='sparse_categorical_crossentropy',
               metrics=['accuracy'])

modelo.summary()



freno_automatico = tf.keras.callbacks.EarlyStopping(
    monitor='val_loss',         #(el error en las imágenes de validación/test).
    patience=4,                #4 es el número perfecto para no perder tiempo y asegurar la máxima calidad.
    restore_best_weights=True #regresa al pasado y se queda con la mejor versión 
)


if not os.path.exists("modelos"):
    os.makedirs("modelos")

guardado_seguro = tf.keras.callbacks.ModelCheckpoint(
    filepath="modelos/modelo_animales.keras", #guardan perma en el disco duro, ModelCheckpoint 
    monitor='val_accuracy',
    save_best_only=True,
    verbose=1
)

print("\nIniciando el entrenamiento del modelo...")
history = modelo.fit( #adaptar  GUARDA EL REGISTRO METRICO PROCESO 
    train_dataset, #el material de estudio
    validation_data=val_dataset, #tareas
    epochs=EPOCHS, #maximo repasar el libro 25 veces
    callbacks=[freno_automatico, guardado_seguro] #prefectos
)

print("\n¡Entrenamiento completado exitosamente y modelo guardado de forma segura")
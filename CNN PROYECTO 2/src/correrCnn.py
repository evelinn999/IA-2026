import tensorflow as tf
import numpy as np
import cv2
import gradio as gr
import os

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

CLASES = ['Araña', 'Ballena', 'Mono', 'Pajaro', 'Rana']
RUTA_MODELO = "modelos/modelo_animales.keras"

print("Cargando modelo...")
try:
    modelo = tf.keras.models.load_model(RUTA_MODELO)
except Exception as e:
    print(f"Error al cargar el modelo: {e}")
    exit()


#funcion prediccon 
def clasificar_animal(imagen):
    if imagen is None:
        return {"subir fotografia de animal": 0.0}

    # rredimoension a 96x96
    img_redimensionada = cv2.resize(imagen, (96, 96))
    img_array = np.expand_dims(img_redimensionada, axis=0)

    # Inferencia
    predicciones = modelo.predict(img_array, verbose=0)[0]

    # formateamos el resultado
    resultados = {CLASES[i]: float(predicciones[i]) for i in range(len(CLASES))}
    
    return resultados


#interface
print("Iniciando aplicación web...")

interfaz = gr.Interface(
    fn=clasificar_animal,                
    inputs=gr.Image(label="Imagen de entrada"),                   
    outputs=gr.Label(num_top_classes=5, label="Resultados de la red"), 
    title="Reconocimiento Animales",
    description="carga una imagen para identificar el tipo de especie",

    theme=gr.themes.Default(primary_hue="pink", secondary_hue="rose"),
    flagging_mode="never"                
)

# Lanzar la aplicación
if __name__ == "__main__":
    interfaz.launch(share=False)
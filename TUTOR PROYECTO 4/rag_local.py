import os
import warnings
warnings.filterwarnings("ignore")
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3" 

from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.llms import Ollama

print("1. Cargando motor RAG y Base de Datos...")
ruta_bd = "./rag_db_violencia" 

#           1. Configuración del Buscador Inteligente (Embeddings y Vector Store)
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
vectorstore = Chroma(persist_directory=ruta_bd, embedding_function=embeddings)
retriever = vectorstore.as_retriever(search_kwargs={"k": 2}) #Ve a la DB y tráeme los 2 documentos/párrafos más relevantes q


#   2. Configuración del Cerebro (Ollama)
print("2. Despertando al Tutor en Ollama...")
llm = Ollama(
    model="llama3-tutor",  # Invoca tu modelo personalizado en Ollama enfocado en tutorías.
    temperature=0.1,       # Una temperatura cercana a 0 hace que el modelo sea estricto, analítico y poco creativo.
    num_predict=250,       # Limite maximo de tokens o palabras en la respuesta
    stop=["Usuario:", "###", "\n\n\n", "Usuario,"] #Esto evita que el modelo empiece a platicar consigo mismo simulando el rol del usuario.
)

# === INICIO DE LA LÓGICA DEL CHATBOT ===
print("\n" + "."*200)
print("¡Welcome! EL CHATBOT ESTÁ ACTIVO.")
print("Escribe 'salir', 'exit' o 'adios' para terminar la ejecución.")
print("."*200)

# Aquí guardaremos el historial de la conversación
memoria_chat = []

while True:
    # 1. Esperamos la pregunta directamente en la terminal
    pregunta = input("\nTú: ")
    
    # Condición de salida del bucle
    if pregunta.lower() in ['salir', 'exit', 'adios']:
        print("\nCerrando tutor... Byeee")
        break

    # Si presionas Enter sin escribir nada, que no haga nada
    if not pregunta.strip():
        continue

    print(f"   [Cargando ...]")
    docs = retriever.invoke(pregunta)  #RAG busca por significado. Extrae el texto de esos 2 fragmentos que encontró y los une en la variable contexto.
    contexto = "\n\n".join([doc.page_content for doc in docs]) #dos textos 
    
    # 2. Formateamos la memoria (Solo tomamos los últimos 2 intercambios para no saturar la RAM/CPU)
    historial_texto = ""
    if memoria_chat:
        historial_texto = "\n".join(memoria_chat[-2:])  #Ahorro de RAM recortando el historial para enviarle únicamente los últimos 2 intercambios
    else:
        historial_texto = "No hay historial."

    # 3. El Prompt Modificado (Ahora incluye el bloque de Historial)
    prompt_magico = f"""### Instrucción:
Eres un tutor analítico especializado en seguridad pública. Responde brevemente basándote SOLO en el contexto. Si el usuario hace referencia a algo anterior, usa el Historial de Chat para entender el contexto.

### Entrada:
Contexto RAG:
{contexto}

Historial de Chat:
{historial_texto}

Pregunta Actual:
{pregunta}

### Respuesta:
"""
    
    print("\nTutor: ", end="", flush=True)
    
    respuesta_completa = ""
    
    # 4. Streaming de la respuesta
    for fragmento in llm.stream(prompt_magico):
        print(fragmento, end="", flush=True)
        respuesta_completa += fragmento
        
    print("\n" + "-" * 60) 

    # 5. Actualizamos la memoria para la siguiente vuelta
    # Guardamos tu pregunta y su respuesta
    interaccion = f"Usuario: {pregunta}\nTutor: {respuesta_completa}"
    memoria_chat.append(interaccion)
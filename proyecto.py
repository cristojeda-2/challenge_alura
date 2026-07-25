import os

# instalar libreria dotenv (Se usa para manejar variables de entorno (como tu HF_TOKEN) de forma segura y ordenada)
# Cargar variables desde el archivo .env

from dotenv import load_dotenv
load_dotenv()
api_key = os.getenv('GEMINI_API_KEY')
GEMINI_API_KEY= api_key

# USANDO LA API KEY E IMPORTAR BIBLIOTECA LANGCHAIN
from langchain_google_genai import ChatGoogleGenerativeAI
llm = ChatGoogleGenerativeAI(
    model="gemini-3.6-flash",
    temperature=0,
    google_api_key=GEMINI_API_KEY,
)

"""CREANDO AGENTE clasificador"""

PROMPT_AGENTE = """
Eres un especialista en CLASIFICACION de materias oficiales de la "Empresa Supermercado Central" para gestionar consultas de los empleados.
Dado el mensaje del usuario, devuelve SÓLO un JSON con:\n
{\n
    "decision": "AUTO_RESOLVER" | "PEDIR_INFO" | "ABRIR_TICKET",\n
    "urgencia": "BAJA" | "MEDIANA" | "ALTA",\n
    "campos_faltantes": ["..."]\n
}\n
Reglas:\n
- **AUTO_RESOLVER**: Preguntas claras sobre las reglas o procedimientos descritos en las politicas (Ej.: "¿Puedo reembolsar el internet para mi oficina en casa?").\n
- **PEDIR_INFO**: Mensajes imprecisos o sin información para identificar el tema o el contexto (Ej.: "Necesito ayuda con una politica").\n
- **ABRIR_TICKET**: Solicitudes de autorización, aprobación o requerimiento especial, o cuando el usuario solicita explicitamente abrir un ticket (Ej.: "Quiero solicitar mis vacaciones legales ").\n

El Agente Clasificador: Analiza el mensaje y decide la acción más adecuada.
"""

# 2.- lIBRERIAS PARA LA SALIDA DEL AGENTE LITERAL
from typing import Literal, List, Dict
from pydantic import BaseModel, Field
class agenteOut(BaseModel):
    decision: Literal["AUTO_RESOLVER", "PEDIR_INFO", "ABRIR_TICKET"]
    urgencia: Literal["BAJA", "MEDIANA", "ALTA"]
    campos_faltantes: List[str] = Field(default_factory=list)

# IMPORTANDO  clases de mensajes usadas en Langchain
# systemMessage:
  # Representa un mensaje de tipo sistema.
  # Se usa para dar instrucciones globales al modelo,
  # por ejemplo: definir su rol, estilo de respuesta o reglas que debe seguir.
# HumanMessage:
  # Representa un mensaje enviado por el usuario (humano).
  # Es el texto de entrada que el modelo debe responder.
from langchain_core.messages import SystemMessage, HumanMessage

#Configurando la cadena del agente clasificador

chain_del_agente = llm.with_structured_output(agenteOut)


#creando la funcion agente
def agente(mensaje: str) -> Dict:
    salida: agenteOut = chain_del_agente.invoke(
        [
            SystemMessage(content=PROMPT_AGENTE),
            HumanMessage(content=mensaje)
        ]
    )
    return salida.model_dump()


"""RAG : Dar archivos de info especifica al LLM mediante archivos (pdf, imagenes, etc), sera la base de su conocimiento especifico de la empresa.
"""

# 1.- IMPORTANDO LIBRERIAS FASISS
#!pip install -q langchain_community faiss-cpu langchain-text-splitters pymupdf

#1. Importando librerías
#2. Inicializando una lista vacía doc[]
#3. Recorriendo los archivos PDF cargados en /content/
from pathlib import Path
from langchain_community.document_loaders import PyPDFLoader

docs = []


for n in Path("docs").glob("*.pdf"):
    try:
        loader = PyPDFLoader(str(n))
        docs.extend(loader.load())
        print(f"Archivo cargado: {n.name}")
    except Exception as e:
        print(f"Error cargando archivo: {n.name}: {e}")


#3.- SEPARAndo DE LOS ARCHIVOS PDF EN CHUNKS O SPLITTER  AQUI CONTENIDO EN VARIABLE: DOCS_SPLITS
from langchain_text_splitters import RecursiveCharacterTextSplitter

splitter = RecursiveCharacterTextSplitter(chunk_size=300, chunk_overlap=30)

docs_splits = splitter.split_documents(docs)


# 5.- #CONFIGURAR EL MODELO DE EMBEDINGS

from langchain_google_genai import GoogleGenerativeAIEmbeddings

modelo_embeddings = GoogleGenerativeAIEmbeddings(
    model="models/gemini-embedding-001",
    google_api_key=GEMINI_API_KEY
)

# 6.- # CARGAR EL VECTORSTORE (FAISS-CPU)
# ES EL ENTORNO POR BUSQUEDA DE SIMILARIDAD DE VECTORES
# Usa el modelo y convierte los chunks(docs_splits) en vectores

from langchain_community.vectorstores import FAISS

vectorstore = FAISS.from_documents(docs_splits, modelo_embeddings)

# variable retriever de busqueda por similaridad y por diccionario (threshold = limite del chunks "k" = chunks relacionados a la pregunta)
retriever = vectorstore.as_retriever(
    search_type="similarity_score_threshold",
    search_kwargs={"score_threshold": 0.3, "k": 3}
)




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
- **AUTO_RESOLVER**: Preguntas claras sobre las reglas o procedimientos descritos en las politicas, o consultas puntuales sobre datos del inventario (stock, precio, proveedor, ubicacion, vencimiento, etc. de un producto o SKU) , "¿Cuánto es el stock actual del SKU FRI-098?").\n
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
#!pip install -q langchain_community faiss-cpu langchain-text-splitters pymupdf openpyxl

#1. Importando librerías
#2. Inicializando una lista vacía doc[]
#3. Recorriendo los archivos PDF cargados en /content/
from pathlib import Path
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from openpyxl import load_workbook

docs = []


for n in Path("docs").glob("*.pdf"):
    try:
        loader = PyPDFLoader(str(n))
        docs.extend(loader.load())
        print(f"Archivo cargado: {n.name}")
    except Exception as e:
        print(f"Error cargando archivo: {n.name}: {e}")


# 2.1.- Cargando archivos XLSX (ej.: inventario de supermercado)
# Cada fila se convierte en un Document en texto natural "Campo: valor",
# usando la primera fila de cada hoja como encabezado.
def cargar_documentos_excel(ruta: Path) -> List[Document]:
    documentos = []
    libro = load_workbook(ruta, data_only=True)

    for nombre_hoja in libro.sheetnames:
        hoja = libro[nombre_hoja]
        filas = hoja.iter_rows(values_only=True)
        encabezado = next(filas, None)
        if not encabezado:
            continue

        for numero_fila, fila in enumerate(filas, start=2):
            if all(valor is None for valor in fila):
                continue

            lineas = [
                f"{campo}: {valor}"
                for campo, valor in zip(encabezado, fila)
                if campo is not None and valor is not None
            ]
            if not lineas:
                continue

            documentos.append(Document(
                page_content="\n".join(lineas),
                metadata={
                    "source": str(ruta),
                    "hoja": nombre_hoja,
                    "fila": numero_fila
                }
            ))

    return documentos


docs_excel = []

for n in Path("docs").glob("*.xlsx"):
    try:
        filas_cargadas = cargar_documentos_excel(n)
        docs_excel.extend(filas_cargadas)
        print(f"Archivo cargado: {n.name} ({len(filas_cargadas)} filas)")
    except Exception as e:
        print(f"Error cargando archivo: {n.name}: {e}")


#3.- SEPARAndo DE LOS ARCHIVOS PDF EN CHUNKS O SPLITTER  AQUI CONTENIDO EN VARIABLE: DOCS_SPLITS
from langchain_text_splitters import RecursiveCharacterTextSplitter

splitter = RecursiveCharacterTextSplitter(chunk_size=300, chunk_overlap=30)

# Las filas del xlsx ya son unidades atómicas: se agregan sin volver a
# partirlas, para no cortar una fila de inventario a la mitad.
docs_splits = splitter.split_documents(docs) + docs_excel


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



# 7..- CARGANDO LIBRERIAS
# 1° es una clase para definir prompts (plantillas de instrucciones) que se envían al modelo de lenguaje.
# 2° es una función que crea un chain (pipeline) para combinar documentos y pasarlos al LLM.
from langchain_core.prompts import ChatPromptTemplate
from langchain_classic.chains.combine_documents import create_stuff_documents_chain

#8.- DEFINIENDO EL PROMT DEL RAG:
prompt_rag = ChatPromptTemplate(
    [
        ("system",
            """Eres el Agente especialista en toda la documentacion interna de la empresa Mercado Central .
            Responde siempre utilizando los conocimientos de las bases de datos pasadas a ti.
            Si no hay informacion sobre la pregunta en los datos, responde solo 'No lo se'.
            """
        ),
        ("human", "Contexto: {context}\nPregunta del empleado: {input}")
    ]
)

# 9.- creando un pipeline que conecta el modelo (llm) con el prompt (prompt_rag) y define cómo se van a meter
# los documentos en la conversación
document_chain = create_stuff_documents_chain(llm, prompt_rag)

#10.- FUNCION DEL BUSQUEDA DEL RAG y librería necesaria
from typing import Dict

#funcion de busqueda
def busqueda_de_respuestas_RAG(pregunta: str) -> Dict:
    documentos_relacionados = retriever.invoke(pregunta)

    if not documentos_relacionados:
        return {
            "pregunta": pregunta,
            "respuesta": "No lo sé",
            "citaciones": [],
            "documentos_encontrados": False
        }
    #bloque de depuracion imprime el promt final
    mensaje = prompt_rag.format(
    context=documentos_relacionados,
    input=pregunta
    )

    answer = document_chain.invoke({
        "input": pregunta,
        "context": documentos_relacionados
    })

    if answer.rstrip(".!?") == "No lo sé":
        return {
            "pregunta": pregunta,
            "respuesta": "No lo sé",
            "citaciones": [],
            "documentos_encontrados": False
        }

    return {
        "pregunta": pregunta,
        "respuesta": answer,
        "citaciones": documentos_relacionados,
        "documentos_encontrados": True
    }


# 11.- Lista global para almacenar resultados
resultados = []

# 12.- función registrar_pregunta
def registrar_pregunta(pregunta: str):
    # Ejecutamos la función del RAG
    r = busqueda_de_respuestas_RAG(pregunta)

    # Guardamos el resultado en la lista global
    resultados.append(r)

    # Mostrar inmediatamente la respuesta
    print("Pregunta:", r["pregunta"])
    print("Respuesta:", r["respuesta"])
    print("Citaciones encontradas:", len(r["citaciones"]))
    print("-" * 40)




#Seteando Landgraph (Gestor de Agentes)


#2.- creando estructura para almacenar los estados
from typing import TypedDict, Optional

#3.- clase que representa el "Estado del Agente" y definiendo sus componentes:
class AgentState(TypedDict, total=False):
      pregunta: str
      agente: dict
      respuesta: Optional[str]
      citaciones: Optional[list]
      documentos_encontrados: Optional[bool]
      rag_exito: bool
      accion_final: str

#4.- funciones que van a actualizar el estado del agente
def nodo_agente(state: AgentState) -> AgentState:
    print("ejecutando nodo agente...");
    return {"agente": agente(state["pregunta"])};




#5.- Implementando los nodos: autoresolver, pedir_info y abrir_tickets

def nodo_auto_resolver(state: AgentState) -> AgentState:
    print("Ejecutando nodo 'auto_resolver'...")
    respuesta_RAG = busqueda_de_respuestas_RAG(state["pregunta"])

    update: AgentState = {
        "respuesta": respuesta_RAG["respuesta"],
        "citaciones": respuesta_RAG["citaciones"],
        "rag_exito": respuesta_RAG["documentos_encontrados"]
    }

    # Analizando la respuesta del RAG
    if respuesta_RAG["documentos_encontrados"]:
        update["accion_final"] = "AUTO_RESOLVER"
    else:
        update["accion_final"] = "pedir_info"

    return update

# 6.- Implementando el nodo pedir información
def nodo_pedir_info(state: AgentState) -> AgentState:
    print("Ejecutando nodo 'pedir_info'...");
    return {
        "respuesta": "Necesito más informaciones sobre tu pedido.",
        "citaciones": [],
        "accion_final": "PEDIR_INFO"
    }

#7.- Implementando el nodo abrir ticket
def nodo_abrir_ticket(state: AgentState) -> AgentState:
    print("Ejecutando nodo 'abrir_ticket'...");
    tri = state["agente"];
    return {
        "respuesta": f"Abrir ticket con urgencia {tri['urgencia']}. Pedido: {state['pregunta']}.",
        "citaciones": [],
        "accion_final": "ABRIR_TICKET"
    }

# 8.- Funciones para la ARISTAS DE DESICION deL "nodo_Agente_clasificador" y la arista de decisión después
# del "nodo_Agente_clasificador"

def arista_decision_agente(state: AgentState) -> str:
    print("Decidiendo el flujo después del nodo 'agente'...")
    tri = state["agente"]

    # Primera decisión según el agente
    if tri["decision"] == "AUTO_RESOLVER":
        return "rag"
    elif tri["decision"] == "PEDIR_INFO":
        return "info"
    else:
        return "ticket"

# 9.- Creando la arista de decisión después del RAG
def arista_decision_rag(state: AgentState) -> str:
    print("Decidiendo el flujo después del nodo 'auto_resolver'...")
    if state["rag_exito"]:
        print("RAG con exito, finalizando el flujo.")
        return "ok"

    # Lógica adicional: revisar si la pregunta implica abrir ticket
    KEYWORDS_ABRIR_TICKET = [
        "aprobación", "aprobar", "excepción", "liberación", "autorización",
        "autorizar", "abrir ticket", "acceso especial", "solicitud"
    ]

    if any(keyword in state["pregunta"].lower() for keyword in KEYWORDS_ABRIR_TICKET):
        print("El nodo_rag a fallado, pero hay palabras relacionadas con abrir ticket.")
        return "ticket"

    print("RAG ha fallado, pediré más informaciones al usuario.")
    return "info"



# 10,. Conectando el estado con el flujo de trabajo
# Esta clase gestionará siempre el estado de nuestro agente en cada nodo y arista
# clases importadas:
from langgraph.graph import START, END, StateGraph
workflow = StateGraph(AgentState)

#Añadiendo nodos al flujo de trabajo
workflow.add_node("agente", nodo_agente)
#estructura para los otros 3 nodos
workflow.add_node("auto_resolver", nodo_auto_resolver)
workflow.add_node("pedir_info", nodo_pedir_info)
workflow.add_node("abrir_ticket", nodo_abrir_ticket)

#11.- Creando aristas y condiciones
workflow.add_edge(START, "agente")
#Debemos definir una función de decisión que determine a dónde ir después del nodo agente
workflow.add_conditional_edges("agente", arista_decision_agente, {
    "rag": "auto_resolver",
    "info": "pedir_info",
    "ticket": "abrir_ticket"
})

# Implementando aristas condicionales
workflow.add_conditional_edges("auto_resolver", arista_decision_rag, {
    "info": "pedir_info",
    "ticket": "abrir_ticket",
    "ok": END
});

workflow.add_edge("pedir_info", END);
# añadiendo casos adicionales al flujo
workflow.add_edge("abrir_ticket", END);
grafo = workflow.compile();



mensajes_de_prueba = [
    "¿Cuales son los pasos para dar de alta a un nuevo proveedor?",
    "¿Quienes integran el comite de compra?.",
    "¿Como se clasifican los proveedores?",
    "¿Cuales son los plazos de pago por categoria?",
    "¿Quién llego a la luna primero?"
]

PREGUNTA =    "¿Quienes integran el comite de compra?"

while True:
    PREGUNTA = input("Ingrese su pregunta (o escriba 'salir' para terminar): ")
    if PREGUNTA.lower() == "salir":
        break


    respuesta = grafo.invoke({"pregunta": PREGUNTA})
    print("")
    print(f"PREGUNTA: {PREGUNTA}")
    print(f"DECISIÓN DEl Agente: {respuesta['agente']['decision']} | URGENCIA: {respuesta['agente']['urgencia']} | ACCIÓN FINAL: {respuesta['accion_final']}")
    print(f"RESPUESTA: {respuesta['respuesta']}")
    if respuesta['citaciones']:
        for i, citacion in enumerate(respuesta['citaciones']):
            print(f"    - CITACIÓN {i + 1}:")
            print(f"      Camino del documento: {citacion.metadata['source']}")
            print(f"      Contenido: {citacion.page_content.replace('\n', '')}")

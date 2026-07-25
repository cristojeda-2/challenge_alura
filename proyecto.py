import os
from pathlib import Path
from typing import Literal, List, Dict, TypedDict, Optional

from dotenv import load_dotenv
from pydantic import BaseModel, Field
from openpyxl import load_workbook

from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langgraph.graph import START, END, StateGraph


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


class agenteOut(BaseModel):
    decision: Literal["AUTO_RESOLVER", "PEDIR_INFO", "ABRIR_TICKET"]
    urgencia: Literal["BAJA", "MEDIANA", "ALTA"]
    campos_faltantes: List[str] = Field(default_factory=list)


class AgentState(TypedDict, total=False):
    pregunta: str
    agente: dict
    respuesta: Optional[str]
    citaciones: Optional[list]
    documentos_encontrados: Optional[bool]
    rag_exito: bool
    accion_final: str


# Cargando archivos XLSX (ej.: inventario de supermercado)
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


def construir_grafo():
    """Carga las variables de entorno, arma el vectorstore RAG (PDFs + inventario)
    y compila el grafo de LangGraph. Se llama una sola vez (por ejemplo, cacheado
    con st.cache_resource en la app de Streamlit)."""

    load_dotenv()
    api_key = os.getenv('GEMINI_API_KEY')

    # USANDO LA API KEY E IMPORTAR BIBLIOTECA LANGCHAIN
    llm = ChatGoogleGenerativeAI(
        model="gemini-3.6-flash",
        temperature=0,
        google_api_key=api_key,
    )

    # Configurando la cadena del agente clasificador
    chain_del_agente = llm.with_structured_output(agenteOut)

    def agente(mensaje: str) -> Dict:
        salida: agenteOut = chain_del_agente.invoke(
            [
                SystemMessage(content=PROMPT_AGENTE),
                HumanMessage(content=mensaje)
            ]
        )
        return salida.model_dump()

    """RAG : Dar archivos de info especifica al LLM mediante archivos (pdf, imagenes, etc),
    sera la base de su conocimiento especifico de la empresa."""

    docs = []
    for n in Path("docs").glob("*.pdf"):
        try:
            loader = PyPDFLoader(str(n))
            docs.extend(loader.load())
            print(f"Archivo cargado: {n.name}")
        except Exception as e:
            print(f"Error cargando archivo: {n.name}: {e}")

    docs_excel = []
    for n in Path("docs").glob("*.xlsx"):
        try:
            filas_cargadas = cargar_documentos_excel(n)
            docs_excel.extend(filas_cargadas)
            print(f"Archivo cargado: {n.name} ({len(filas_cargadas)} filas)")
        except Exception as e:
            print(f"Error cargando archivo: {n.name}: {e}")

    # SEPARANDO LOS ARCHIVOS PDF EN CHUNKS (SPLITTER)
    splitter = RecursiveCharacterTextSplitter(chunk_size=300, chunk_overlap=30)

    # Las filas del xlsx ya son unidades atómicas: se agregan sin volver a
    # partirlas, para no cortar una fila de inventario a la mitad.
    docs_splits = splitter.split_documents(docs) + docs_excel

    # CONFIGURAR EL MODELO DE EMBEDINGS
    modelo_embeddings = GoogleGenerativeAIEmbeddings(
        model="models/gemini-embedding-001",
        google_api_key=api_key
    )

    # CARGAR EL VECTORSTORE (FAISS-CPU)
    vectorstore = FAISS.from_documents(docs_splits, modelo_embeddings)

    # variable retriever de busqueda por similaridad (threshold = limite del score, k = chunks relacionados)
    retriever = vectorstore.as_retriever(
        search_type="similarity_score_threshold",
        search_kwargs={"score_threshold": 0.3, "k": 3}
    )

    # DEFINIENDO EL PROMPT DEL RAG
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

    # pipeline que conecta el modelo (llm) con el prompt (prompt_rag)
    document_chain = create_stuff_documents_chain(llm, prompt_rag)

    def busqueda_de_respuestas_RAG(pregunta: str) -> Dict:
        documentos_relacionados = retriever.invoke(pregunta)

        if not documentos_relacionados:
            return {
                "pregunta": pregunta,
                "respuesta": "No lo sé",
                "citaciones": [],
                "documentos_encontrados": False
            }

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

    # Seteando Landgraph (Gestor de Agentes)

    def nodo_agente(state: AgentState) -> AgentState:
        print("ejecutando nodo agente...")
        return {"agente": agente(state["pregunta"])}

    # Implementando los nodos: autoresolver, pedir_info y abrir_tickets
    def nodo_auto_resolver(state: AgentState) -> AgentState:
        print("Ejecutando nodo 'auto_resolver'...")
        respuesta_RAG = busqueda_de_respuestas_RAG(state["pregunta"])

        update: AgentState = {
            "respuesta": respuesta_RAG["respuesta"],
            "citaciones": respuesta_RAG["citaciones"],
            "rag_exito": respuesta_RAG["documentos_encontrados"]
        }

        if respuesta_RAG["documentos_encontrados"]:
            update["accion_final"] = "AUTO_RESOLVER"
        else:
            update["accion_final"] = "pedir_info"

        return update

    def nodo_pedir_info(state: AgentState) -> AgentState:
        print("Ejecutando nodo 'pedir_info'...")
        return {
            "respuesta": "Necesito más informaciones sobre tu pedido.",
            "citaciones": [],
            "accion_final": "PEDIR_INFO"
        }

    def nodo_abrir_ticket(state: AgentState) -> AgentState:
        print("Ejecutando nodo 'abrir_ticket'...")
        tri = state["agente"]
        return {
            "respuesta": f"Abrir ticket con urgencia {tri['urgencia']}. Pedido: {state['pregunta']}.",
            "citaciones": [],
            "accion_final": "ABRIR_TICKET"
        }

    # ARISTAS DE DECISION del "nodo_agente" y del "nodo_auto_resolver"
    def arista_decision_agente(state: AgentState) -> str:
        print("Decidiendo el flujo después del nodo 'agente'...")
        tri = state["agente"]

        if tri["decision"] == "AUTO_RESOLVER":
            return "rag"
        elif tri["decision"] == "PEDIR_INFO":
            return "info"
        else:
            return "ticket"

    def arista_decision_rag(state: AgentState) -> str:
        print("Decidiendo el flujo después del nodo 'auto_resolver'...")
        if state["rag_exito"]:
            print("RAG con exito, finalizando el flujo.")
            return "ok"

        KEYWORDS_ABRIR_TICKET = [
            "aprobación", "aprobar", "excepción", "liberación", "autorización",
            "autorizar", "abrir ticket", "acceso especial", "solicitud"
        ]

        if any(keyword in state["pregunta"].lower() for keyword in KEYWORDS_ABRIR_TICKET):
            print("El nodo_rag a fallado, pero hay palabras relacionadas con abrir ticket.")
            return "ticket"

        print("RAG ha fallado, pediré más informaciones al usuario.")
        return "info"

    # Conectando el estado con el flujo de trabajo
    workflow = StateGraph(AgentState)

    workflow.add_node("agente", nodo_agente)
    workflow.add_node("auto_resolver", nodo_auto_resolver)
    workflow.add_node("pedir_info", nodo_pedir_info)
    workflow.add_node("abrir_ticket", nodo_abrir_ticket)

    workflow.add_edge(START, "agente")
    workflow.add_conditional_edges("agente", arista_decision_agente, {
        "rag": "auto_resolver",
        "info": "pedir_info",
        "ticket": "abrir_ticket"
    })
    workflow.add_conditional_edges("auto_resolver", arista_decision_rag, {
        "info": "pedir_info",
        "ticket": "abrir_ticket",
        "ok": END
    })

    workflow.add_edge("pedir_info", END)
    workflow.add_edge("abrir_ticket", END)

    return workflow.compile()


if __name__ == "__main__":
    grafo = construir_grafo()

    mensajes_de_prueba = [
        "¿Cuales son los pasos para dar de alta a un nuevo proveedor?",
        "¿Quienes integran el comite de compra?.",
        "¿Como se clasifican los proveedores?",
        "¿Cuales son los plazos de pago por categoria?",
        "¿Quién llego a la luna primero?"
    ]

    PREGUNTA = "¿Quienes integran el comite de compra?"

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
                print(f"      Contenido: {citacion.page_content.replace(chr(10), '')}")

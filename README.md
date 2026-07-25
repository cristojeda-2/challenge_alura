# Asistente Mercado Central

Agente virtual para empleados de un supermercado ficticio ("Mercado Central 24h"), capaz de **clasificar** una consulta, **responder automáticamente** usando la documentación interna (políticas, reglamentos, FAQ e inventario) y **derivarla** cuando corresponde (pedir más datos o abrir un ticket).

Proyecto desarrollado como parte del **Challenge Alura – Agentes de IA**.

** App en nube Streamlit:** https://challengealura-cpzuhpszq8ewkdbiudyvqb.streamlit.app/

![Asistente Mercado Central respondiendo sobre la estructura organizacional](img/webchat.png)

---

## Arquitectura

El proyecto combina un **agente clasificador**, un sistema de **RAG (Retrieval-Augmented Generation)** y un **grafo de decisión (LangGraph)** que conecta todo, con una interfaz Web de chat hecha en **Streamlit**.

```mermaid
flowchart TD
    U[Usuario escribe una pregunta] --> A[Nodo Agente Clasificador]
    A -->|AUTO_RESOLVER| R[Nodo Auto Resolver + RAG]
    A -->|PEDIR_INFO| I[Nodo Pedir Info]
    A -->|ABRIR_TICKET| T[Nodo Abrir Ticket]

    R -->|Encontró la respuesta| END1[Fin: responde con citaciones]
    R -->|No encontró nada| DEC{¿Menciona<br/>aprobación/autorización?}
    DEC -->|Sí| T
    DEC -->|No| I

    I --> END2[Fin: pide más información]
    T --> END3[Fin: confirma apertura de ticket]
```

**Piezas clave:**

| Componente | Rol |
|---|---|
| **Gemini (`gemini-3.6-flash`)** vía `langchain-google-genai` | Modelo de lenguaje que clasifica la consulta y redacta las respuestas |
| **Agente clasificador** | Analiza el mensaje y decide: `AUTO_RESOLVER`, `PEDIR_INFO` o `ABRIR_TICKET`, y estima la `urgencia` |
| **RAG (FAISS + embeddings de Gemini)** | Busca en la documentación interna (PDFs) y en el inventario (Excel) los fragmentos más relevantes antes de responder |
| **LangGraph (`StateGraph`)** | Conecta los nodos (`agente`, `auto_resolver`, `pedir_info`, `abrir_ticket`) con aristas de decisión, manteniendo un estado (`AgentState`) compartido |
| **Streamlit (`app.py`)** | Interfaz de chat web: muestra la decisión del agente, la respuesta y las citaciones de los documentos usados |

**Fuentes de conocimiento (`docs/`):**
- Manual de proveedores y políticas de compra
- Política de atención al cliente, cambios y devoluciones
- Preguntas frecuentes (clientes y empleados)
- Reglamento interno y operativo
- Inventario de supermercado (Excel — stock, SKU, ubicación, proveedor, vencimiento, etc.)

---

## Ejemplos de preguntas y respuestas

**1. Consulta de inventario → `AUTO_RESOLVER`**
> **Pregunta:** ¿Cuál es el stock actual del SKU LAT-062?
> **Respuesta:** El stock actual del SKU LAT-062 es 200 unidades.
> *(Decisión: AUTO_RESOLVER | Urgencia: BAJA)*

**2. Consulta sobre políticas internas → `AUTO_RESOLVER`**
> **Pregunta:** ¿Cuál es la estructura organizacional de la empresa Mercado Central?
> **Respuesta:** De acuerdo con la documentación interna (Organigrama General de Tienda): 1. Dirección Regional, 2. Gerente de Tienda (Sucursal), 3. Subgerente Operativo.
> *(Decisión: AUTO_RESOLVER | Urgencia: BAJA)*

**3. Mensaje ambiguo → `PEDIR_INFO`**
> **Pregunta:** Necesito ayuda con una política.
> **Respuesta:** Necesito más informaciones sobre tu pedido.
> *(Decisión: PEDIR_INFO)*

**4. Solicitud especial → `ABRIR_TICKET`**
> **Pregunta:** Quiero solicitar mis vacaciones legales.
> **Respuesta:** Abrir ticket con urgencia MEDIANA. Pedido: Quiero solicitar mis vacaciones legales.
> *(Decisión: ABRIR_TICKET)*

**5. Preguntas de Clientes → `AUTO_RESOLVER`**
> **Pregunta:** Donde estan ubicadas las sucursales de Mercado Central.
> **Respuesta:** Mercado Central 24 hrs cuentacon presencia en Mexico y diversas ciudades de America Latina-
> *(Decisión: AUTO_RESOLVER | Urgencia: BAJA)*

---

##  Cómo ejecutar el proyecto localmente

### Requisitos previos
- Python 3.12
- Una API key de Gemini ([Google AI Studio](https://aistudio.google.com/apikey))

## Pasos

1. **Clonar el repositorio**
   ```bash
   git clone https://github.com/cristojeda-2/challenge_alura.git
   cd challenge_alura
   ```

2. **Crear un entorno virtual e instalar dependencias desde terminal**
   ```bash
   python -m venv venv
   venv\Scripts\activate      # Windows
   # source venv/bin/activate  # macOS/Linux

   pip install -r requirements.txt
   ```

3. **Configurar la API key**
   Copia `.plantilla_env` a un archivo `.env` y completa tu clave:
   ```
   GEMINI_API_KEY='tu_api_key_aqui'
   ```

4. **Verificar que la carpeta `docs/` tenga los documentos**
   El asistente necesita los PDFs y el Excel de `docs/` para poder responder con RAG.

5. **Ejecutar la app de Streamlit**
   ```bash
   streamlit run app.py
   ```
   Se abrirá en `http://localhost:8501`. La primera pregunta tarda un poco más porque se construye el índice de documentos (FAISS); luego queda en caché.

   *(Alternativa de uso: `python proyecto.py` ejecuta la versión de consola/CLI original, con preguntas por `input()`.)*

---

## Estructura del proyecto

```
challenge_alura/
├── app.py            # Interfaz de chat en Streamlit
├── proyecto.py        # Agente clasificador + RAG + grafo de LangGraph
├── requirements.txt    # Dependencias del proyecto
├── docs/               # Documentación interna e inventario (fuente del RAG)
├── img/                 # Capturas de pantalla usadas en este README
└── .plantilla_env       # Plantilla para crear tu propio archivo .env
```

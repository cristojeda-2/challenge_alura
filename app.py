# Traemos la herramienta que nos deja armar la página web (Streamlit)
# y la función que ya construimos en proyecto.py, que arma todo el "cerebro"
# del asistente (el agente + el buscador de documentos).
import streamlit as st

from proyecto import construir_grafo

# Configurando cómo se ve la pestaña del navegador: el título y el ícono.
st.set_page_config(page_title="Asistente Mercado Central", page_icon="🛒")

# Título grande y una descripción corta que aparecen arriba de la página.
st.title("🛒 Asistente Mercado Central")
st.caption("Agente clasificador + RAG sobre políticas, procedimientos e inventario.")


# Esta función arma el "cerebro" (lee los documentos y prepara al agente).
# Streamlit recuerda el resultado gracias a @st.cache_resource, así que
# este trabajo pesado se hace una sola vez y no cada vez que alguien pregunta algo.
@st.cache_resource(show_spinner="Cargando documentos y construyendo el grafo de agentes...")
def obtener_grafo():
    return construir_grafo()


# Guardamos el "cerebro" ya listo en una variable para usarlo más abajo.
grafo = obtener_grafo()

# La página se recarga cada vez que el usuario escribe algo, así que necesitamos
# un lugar donde "recordar" la conversación de principio a fin. Si todavía no
# existe ese lugar, lo creamos vacío.
if "historial" not in st.session_state:
    st.session_state.historial = []

# Volvemos a mostrar en pantalla todos los mensajes anteriores (los que ya
# se guardaron en el historial), para que la conversación no desaparezca
# cada vez que se recarga la página.
for mensaje in st.session_state.historial:
    with st.chat_message(mensaje["role"]):
        st.markdown(mensaje["content"])

# Este es el cuadro de texto donde el usuario escribe su pregunta.
pregunta = st.chat_input("Escribe tu pregunta...")

# Todo lo de aquí abajo solo pasa si el usuario realmente escribió y envió algo.
if pregunta:
    # Guardamos la pregunta del usuario en el historial y la mostramos en pantalla.
    st.session_state.historial.append({"role": "user", "content": pregunta})
    with st.chat_message("user"):
        st.markdown(pregunta)

    # Ahora le toca "hablar" al asistente.
    with st.chat_message("assistant"):
        # Mientras el asistente busca la respuesta, mostramos un mensaje de espera.
        with st.spinner("Pensando..."):
            respuesta = grafo.invoke({"pregunta": pregunta})

        # Mostramos un resumen de lo que decidió el agente: si podía resolverlo
        # solo, si necesitaba más información, o si había que abrir un ticket,
        # junto con qué tan urgente era.
        agente_info = respuesta["agente"]
        st.markdown(
            f"**Decisión:** {agente_info['decision']} &nbsp;|&nbsp; "
            f"**Urgencia:** {agente_info['urgencia']} &nbsp;|&nbsp; "
            f"**Acción final:** {respuesta['accion_final']}"
        )
        # Mostramos la respuesta final para el usuario.
        st.markdown(respuesta["respuesta"])

        # Si la respuesta vino acompañada de fuentes (partes de los documentos
        # que se usaron para responder), las mostramos dentro de un cuadro
        # que se puede desplegar, para no saturar la pantalla.
        citaciones = respuesta.get("citaciones") or []
        if citaciones:
            with st.expander(f"Ver {len(citaciones)} citación(es)"):
                for i, citacion in enumerate(citaciones, start=1):
                    st.markdown(f"**Citación {i}** — `{citacion.metadata.get('source', '')}`")
                    st.text(citacion.page_content)

    # Por último, guardamos también la respuesta del asistente en el historial,
    # para que quede registrada junto con la pregunta.
    st.session_state.historial.append({
        "role": "assistant",
        "content": respuesta["respuesta"]
    })

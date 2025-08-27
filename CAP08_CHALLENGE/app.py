import streamlit as st
from langchain_core.messages import AIMessage, HumanMessage

# Importar la función para crear el agente desde tu módulo existente
from src.agent import create_research_agent


def split_response_and_sources(text):
    """
    Función auxiliar para separar la respuesta principal de la sección de fuentes.
    """
    try:
        # Intenta encontrar la sección de fuentes
        fuentes_index = text.index("Fuentes:")
        # Divide el texto en dos partes
        respuesta_cuerpo = text[:fuentes_index].strip()
        fuentes = text[fuentes_index:].strip()
        return respuesta_cuerpo, fuentes
    except ValueError:
        # Si no se encuentra "Fuentes:", devuelve el texto completo y None
        return text, None


st.set_page_config(page_title="Agente de Investigación", page_icon="🤖")

st.title("🤖 Agente de Investigación con Gemini y LangChain")

st.info(
    "Hazme cualquier pregunta y utilizaré mis herramientas de búsqueda en internet para encontrar la respuesta más actualizada y completa, citando siempre mis fuentes."
)


# Usar el caché de Streamlit para inicializar el agente solo una vez
@st.cache_resource
def load_agent():
    """
    Carga y cachea el agente de investigación para evitar recrearlo en cada interacción.
    """
    return create_research_agent()


research_agent = load_agent()

# Inicializar el historial de chat en el estado de la sesión si no existe
if "messages" not in st.session_state:
    st.session_state.messages = [
        AIMessage(content="¡Hola! ¿En qué puedo ayudarte hoy?")
    ]

# Mostrar los mensajes del historial en cada re-ejecución de la app
for message in st.session_state.messages:
    with st.chat_message(message.type):
        st.markdown(message.content)

# Aceptar la entrada del usuario
if prompt := st.chat_input("¿Sobre qué te gustaría investigar?"):
    # Añadir el mensaje del usuario al historial y mostrarlo
    st.session_state.messages.append(HumanMessage(content=prompt))
    with st.chat_message("user"):
        st.markdown(prompt)

    # Mostrar la respuesta del agente en streaming
    with st.chat_message("assistant"):
        placeholder = st.empty()
        full_response = ""

        # Llamar al agente para obtener la respuesta en streaming
        response_stream = research_agent.stream(
            {"input": prompt, "chat_history": st.session_state.messages[:-1]}
        )

        # Iterar sobre el flujo de respuesta y concatenar los fragmentos
        for chunk in response_stream:
            if "output" in chunk:
                full_response += chunk["output"]
                placeholder.markdown(full_response + "▌")

        # Separar el cuerpo de la respuesta de las fuentes
        respuesta_cuerpo, fuentes = split_response_and_sources(full_response)
        
        # Mostrar el cuerpo principal de la respuesta
        placeholder.markdown(respuesta_cuerpo)
        
        # Si hay fuentes, las muestra en un bloque separado
        if fuentes:
            st.markdown(fuentes)

    # Añadir la respuesta completa del agente al historial de la sesión
    st.session_state.messages.append(AIMessage(content=full_response))
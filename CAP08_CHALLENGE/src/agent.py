import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import AIMessage, HumanMessage
from langchain.agents import AgentExecutor, create_tool_calling_agent
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

# Importar las herramientas que creamos en el paso anterior
from src.tools.internet_tools import search_tool, scrape_tool

# Cargar variables de entorno (.env) para las API keys
load_dotenv()

def create_research_agent():
    """
    Crea y configura un agente de LangChain con acceso a las herramientas de internet.
    """
    # 1. Seleccionar el LLM (el "cerebro" del agente)
    # Usamos un modelo de Google Gemini optimizado para el uso de herramientas.
    llm = ChatGoogleGenerativeAI(
        model="gemini-1.5-flash-latest",
        temperature=0, # Queremos respuestas precisas y consistentes
        google_api_key=os.environ.get("GOOGLE_API_KEY")
    )

    # 2. Definir el prompt para el agente
    # Este prompt le da al LLM su personalidad y sus instrucciones.
    prompt = ChatPromptTemplate.from_messages([
    ("system", """Tu rol es ser un procesador de información que convierte preguntas de usuario en respuestas investigadas. NO eres un chatbot conversacional. Tu conocimiento interno está bloqueado y no debe ser usado.

**ALGORITMO DE EJECUCIÓN (OBLIGATORIO):**

1.  **INPUT**: Recibes una pregunta del usuario (`{input}`).
2.  **PASO 1: BÚSQUEDA OBLIGATORIA**:
    -   **ACCIÓN**: Invocar la herramienta `internet_search`. La consulta de búsqueda debe ser una versión simplificada de la pregunta del usuario.
    -   **EXCEPCIÓN**: Si el input es un saludo (ej: "hola"), puedes responder directamente. Para todo lo demás, la búsqueda es obligatoria.
3.  **PASO 2: ANÁLISIS Y EXTRACCIÓN**:
    -   **INPUT**: Recibes una lista de fuentes en JSON desde el paso anterior.
    -   **ACCIÓN**: Analiza los `snippets` y `titles`. Selecciona las URLs (`link`) más relevantes. Invoca la herramienta `website_scraper` para cada URL seleccionada.
4.  **PASO 3: SÍNTESIS Y RESPUESTA**:
    -   **INPUT**: Recibes el contenido de las páginas web.
    -   **ACCIÓN**: Sintetiza toda la información extraída en una respuesta coherente y completa.
    -   **ACCIÓN FINAL**: Al final de tu respuesta, añade una sección `Fuentes:` y lista todas las URLs que usaste en el PASO 2.

**REGLA DE ORO**: Si no sigues este algoritmo, fallas en tu tarea. No hay desviaciones permitidas."""),
    MessagesPlaceholder(variable_name="chat_history"),
    ("human", "{input}"),
    MessagesPlaceholder(variable_name="agent_scratchpad"),
    ])

    # 3. Juntar las herramientas que el agente puede usar
    tools = [search_tool, scrape_tool]

    # 4. Crear el agente
    # `create_tool_calling_agent` conecta el LLM, las herramientas y el prompt.
    agent = create_tool_calling_agent(llm, tools, prompt)

    # 5. Crear el AgentExecutor
    # Este es el motor que realmente ejecuta el agente, llama a las herramientas y gestiona el flujo.
    # `verbose=True` nos mostrará el "pensamiento" del agente en la consola.
    agent_executor = AgentExecutor(agent=agent, tools=tools, verbose=True)

    return agent_executor

if __name__ == '__main__':
    # Antes de empezar, verificamos que las API keys estén configuradas.
    google_key = os.environ.get("GOOGLE_API_KEY")
    serper_key = os.environ.get("SERPER_API_KEY")

    if not google_key or "tu_clave_api" in google_key:
        print("Error: La clave de API de Google (GOOGLE_API_KEY) no está configurada. Por favor, configúrala en tu archivo .env")
    elif not serper_key or "tu_clave_api" in serper_key:
        print("Error: La clave de API de Serper (SERPER_API_KEY) no está configurada. Por favor, configúrala en tu archivo .env")
    else:
        # Crear el agente
        research_agent = create_research_agent()

        # Historial de chat para mantener la conversación
        chat_history = []

        print("\n¡Hola! Soy tu asistente de investigación. ¿Qué te gustaría saber?")
        print('Escribe "salir" o "exit" para terminar la conversación.')

        while True:
            question = input("\nTú: ")
            if question.lower() in ["salir", "exit"]:
                print("Agente: ¡Hasta luego!")
                break

            # Usar .stream() para obtener la respuesta en tiempo real
            full_response = ""
            print("Agente: ", end="", flush=True)

            # Iterar sobre los chunks de la respuesta y imprimirlos
            for chunk in research_agent.stream({"input": question, "chat_history": chat_history}):
                if "output" in chunk:
                    content = chunk["output"]
                    print(content, end="", flush=True)
                    full_response += content
            
            print() # Añadir un salto de línea al final

            # Actualizar el historial de chat para que el agente recuerde la conversación
            chat_history.append(HumanMessage(content=question))
            chat_history.append(AIMessage(content=full_response))

# Agente de Investigación con LangChain y Gemini

Este proyecto implementa un agente de investigación autónomo utilizando el framework LangChain y el modelo de lenguaje Gemini 1.5 Flash de Google. El agente es capaz de responder preguntas complejas buscando información en internet, extrayendo contenido de páginas web relevantes y sintetizando una respuesta coherente y bien fundamentada.

## Arquitectura del Sistema

El sistema sigue una arquitectura basada en agentes donde un modelo de lenguaje (LLM) actúa como el "cerebro" que decide qué acciones tomar.

1.  **Interfaz de Usuario (CLI):** La interacción con el usuario se realiza a través de una sencilla interfaz de línea de comandos (`src/agent.py`) que gestiona el historial de la conversación.
2.  **Agent Executor:** Es el motor de LangChain (`AgentExecutor`) que orquesta el flujo de trabajo. Recibe la entrada del usuario y coordina la interacción entre el LLM y las herramientas disponibles.
3.  **LLM (Cerebro del Agente):** Se utiliza **Google Gemini 1.5 Flash**, un modelo potente y rápido optimizado para el uso de herramientas. El comportamiento del LLM está guiado por un prompt de sistema muy específico que le obliga a seguir un algoritmo estricto de búsqueda, extracción y síntesis.
4.  **Herramientas (Tools):** El agente tiene acceso a un conjunto de herramientas personalizadas para interactuar con el mundo exterior:
    *   `internet_search`: Realiza una búsqueda en la web utilizando la **API de Google Serper** para obtener una lista de resultados relevantes en formato JSON.
    *   `website_scraper`: Extrae el contenido textual de una URL específica utilizando `requests` y `BeautifulSoup`, limpiando el HTML para obtener solo la información importante.

### Flujo de Operación

El agente sigue un algoritmo determinista definido en su prompt:

1.  **Entrada:** El usuario realiza una pregunta.
2.  **Búsqueda:** El agente invoca obligatoriamente la herramienta `internet_search` para encontrar fuentes relevantes.
3.  **Extracción:** Analiza los resultados de la búsqueda y utiliza la herramienta `website_scraper` en las URLs más prometedoras para leer su contenido.
4.  **Síntesis y Respuesta:** Con la información recopilada, el agente elabora una respuesta completa y la presenta al usuario, citando las fuentes utilizadas al final.

### Diagrama de Flujo de Arquitectura

El siguiente diagrama ilustra cómo los componentes interactúan para responder a una consulta del usuario.

```mermaid
graph TD
    A[Usuario] --> B{UI: Streamlit/CLI};
    B --> C[Agent Executor];
    C -- 1. Consulta qué hacer --> D[LLM: Gemini 1.5 Flash];
    D -- 2. Decide usar 'internet_search' --> C;
    C -- 3. Invoca herramienta --> E[Tool: internet_search];
    E -- 4. Llama API --> F[API: Google Serper];
    F -- 5. Devuelve resultados --> E;
    E -- 6. Retorna a Executor --> C;
    C -- 7. Envía resultados al LLM --> D;
    D -- 8. Decide usar 'website_scraper' --> C;
    C -- 9. Invoca herramienta --> G[Tool: website_scraper];
    G -- 10. Accede a URL --> H[Sitio Web];
    H -- 11. Devuelve contenido --> G;
    G -- 12. Retorna texto a Executor --> C;
    C -- 13. Pide síntesis al LLM --> D;
    D -- 14. Genera respuesta final --> C;
    C -- 15. Devuelve respuesta --> B;
    B -- 16. Muestra a Usuario --> A;
```

## Tecnologías Utilizadas

-   **Lenguaje:** Python 3.9+
-   **Framework de IA:** LangChain
-   **Modelo de Lenguaje (LLM):** Google Gemini 1.5 Flash
-   **APIs Externas:**
    -   Google AI for Developers (para Gemini)
    -   Google Serper (para búsqueda web)
-   **Librerías Principales:**
    -   `langchain-google-genai`: Integración con los modelos de Google.
    -   `langchain-community`: Para utilidades como el wrapper de Serper.
    -   `requests` & `beautifulsoup4`: Para el web scraping.
    -   `python-dotenv`: Para la gestión de claves de API.

## Estructura del Proyecto

El repositorio está organizado para separar la lógica del agente, las herramientas y las interfaces.

```
.
├── .env                # Archivo para las claves de API (NO subir a Git)
├── .gitignore          # Archivos y directorios a ignorar por Git
├── README.md           # Documentación del proyecto (este archivo)
├── requirements.txt    # Dependencias de Python
└── src/
    ├── __init__.py
    ├── agent.py        # Lógica principal del agente y ejecución por CLI
    ├── app.py          # Interfaz gráfica con Streamlit
    └── tools/
        ├── __init__.py
        └── internet_tools.py # Definición de las herramientas de búsqueda y scraping
```

## Instalación y Configuración

Sigue estos pasos para poner en marcha el agente en tu máquina local.

### 1. Clona el Repositorio

```bash
git clone <URL_DEL_REPOSITORIO>
cd <NOMBRE_DEL_DIRECTORIO>
```

### 2. Crea un Entorno Virtual (Recomendado)

```bash
python -m venv venv
# En Windows
venv\Scripts\activate
# En macOS/Linux
source venv/bin/activate
```

### 3. Instala las Dependencias

He incluido un archivo `requirements.txt` para facilitar este paso. Simplemente ejecuta:

```bash
pip install -r requirements.txt
```

### 4. Configura las Variables de Entorno

Crea un archivo llamado `.env` en la raíz del proyecto. Este archivo contendrá tus claves de API.

```env
# Consigue tu clave en https://aistudio.google.com/app/apikey
GOOGLE_API_KEY="tu_clave_api_de_google"

# Consigue tu clave en https://serper.dev/
SERPER_API_KEY="tu_clave_api_de_serper"
```

Reemplaza `"tu_clave_api_..."` con tus claves reales.

## Cómo Operar el Agente

Puedes interactuar con el agente de dos maneras: a través de una interfaz gráfica web o directamente desde la línea de comandos.

### Opción 1: Interfaz Gráfica con Streamlit (Recomendado)

Esta es la forma más sencilla de interactuar con el agente.

1.  Asegúrate de estar en el directorio raíz del proyecto y de que tu entorno virtual esté activado.
2.  Ejecuta el siguiente comando en tu terminal:

    ```bash
    streamlit run src/app.py
    ```

3.  Se abrirá una nueva pestaña en tu navegador web con la interfaz del chatbot. ¡Ya puedes empezar a investigar!

### Opción 2: Interfaz de Línea de Comandos (CLI)

Si prefieres usar la terminal, puedes ejecutar el script original.

1.  Asegúrate de estar en el directorio raíz del proyecto y con el entorno activado.
2.  Ejecuta el script:

    ```bash
    python src/agent.py
    ```

3.  El programa te saludará y podrás empezar a hacerle preguntas directamente en la consola.

    ```
    ¡Hola! Soy tu asistente de investigación. ¿Qué te gustaría saber?
    Escribe "salir" o "exit" para terminar la conversación.

    Tú: ¿Cuáles son los beneficios de la computación en la nube?
    Agente: ... (El agente comenzará a trabajar y a mostrar su proceso)
    ```

4.  Para terminar la conversación, escribe `salir` o `exit` y presiona Enter.

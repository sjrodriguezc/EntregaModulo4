import os
import requests
import json
from bs4 import BeautifulSoup
from dotenv import load_dotenv
from langchain.agents import Tool
from langchain_community.utilities import GoogleSerperAPIWrapper

# Carga las variables de entorno desde el archivo .env
load_dotenv()


def _search_serper(query: str) -> str:
    """
    Utiliza la API de Google Serper para realizar una búsqueda.
    Retorna una cadena JSON con los resultados orgánicos, incluyendo título, enlace y snippet.
    """
    api_key = os.environ.get("SERPER_API_KEY")
    if not api_key or "tu_clave_api" in api_key:
        return "Error: La clave de API de Serper (SERPER_API_KEY) no está configurada o es inválida. Por favor, configúrala en tu archivo .env."

    try:
        search = GoogleSerperAPIWrapper(
            serper_api_key=api_key,
            k=5  # Pedimos los 5 resultados más relevantes
        )
        # Usar .results() para obtener datos estructurados en lugar de .run()
        results_dict = search.results(query)
        
        if not results_dict.get("organic"):
            return "No se encontraron resultados de búsqueda."

        # Formatear los resultados como una cadena JSON para que el LLM los procese
        return json.dumps(results_dict.get("organic", []))
    except Exception as e:
        return f"Error al realizar la búsqueda con Serper: {e}"


def _scrape_website(url: str) -> str:
    """
    Extrae el texto principal de una página web usando requests y BeautifulSoup.
    """
    print(f"\nExtrayendo texto de {url}...")
    try:
        headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'
        }
        response = requests.get(url, timeout=15, headers=headers)
        response.raise_for_status()  # Lanza un error para códigos 4xx/5xx

        soup = BeautifulSoup(response.text, "lxml")

        # Eliminar elementos no deseados como scripts, estilos, navs y footers para limpiar el contenido
        for element in soup(["script", "style", "nav", "footer", "header"]):
            element.decompose()

        # Extraer texto del cuerpo principal, limpiar y unir
        text = soup.body.get_text(separator=' ', strip=True) if soup.body else ""

        # Limita la cantidad de texto para no sobrecargar el LLM
        return text[:4000]
    except requests.RequestException as e:
        return f"Error al acceder a la URL {url}: {e}"
    except Exception as e:
        return f"Ocurrió un error inesperado al procesar la URL {url}: {e}"


# Envolvemos las funciones en la clase Tool de LangChain para que el agente pueda usarlas
search_tool = Tool(
    name="internet_search",
    func=_search_serper,
    description="Busca en internet información sobre una consulta. Devuelve una cadena JSON con una lista de resultados, cada uno con 'title', 'link' y 'snippet'. Debes usar esta herramienta para encontrar URLs que luego puedes pasar a la herramienta 'website_scraper'."
)

scrape_tool = Tool(
    name="website_scraper",
    func=_scrape_website,
    description="Útil para obtener el contenido de una página web. La entrada debe ser una URL válida."
)

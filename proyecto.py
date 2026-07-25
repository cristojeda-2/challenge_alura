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
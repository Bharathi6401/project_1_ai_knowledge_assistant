import os
from dotenv import load_dotenv
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_chroma import Chroma
load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")
MODEL="gemini-embedding-001"

if not api_key:
    raise ValueError("Cannot get the api key check env file")

embeddings=GoogleGenerativeAIEmbeddings(api_key=api_key,model=MODEL)
vector = embeddings.embed_query("What is the company leave policy?")
print(len(vector))
import pathlib  
import os
from dotenv import load_dotenv
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from langchain_classic.retrievers import BM25Retriever
from langchain_classic.retrievers import ContextualCompressionRetriever
from langchain_cohere import CohereRerank
from langchain_classic.retrievers import EnsembleRetriever

load_dotenv()

COHERE_API_KEY = os.getenv("COHERE_API_KEY")
if not COHERE_API_KEY:
    raise ValueError("Invalid Cohere API key")

def pdf_loader():

    path =  input("Paste the path of your pdf : ").strip().strip('"')

    if not os.path.exists(path):
        raise ValueError("Path is incorrect")

    loader = PyPDFLoader()

    try:
        doc =  loader.load()
        print(f"length of pages : {len(doc)}")
        splitter = RecursiveCharacterTextSplitter()
        chunks =  splitter.split_documents(doc)
    
    except Exception as error:
        raise ValueError("Error while loading the Resume")

    return chunks


def get_vectorstore():

    chunks =  pdf_loader()
    persist_directory = r"C:\Users\JANARTHAN\Downloads\Job-Application-Copilot\src"

    embeddings = HuggingFaceEmbeddings(
        model_name = "BAII/bge-m3"
    )

    try:
        vectorstore = Chroma.from_documents(
            documents=chunks,
            persist_directory= persist_directory,
            embedding= embeddings,
            collection_name = "resume"
        )
    
    except Exception as error:
        raise ValueError("Error while creating vectorstore")

    return vectorstore


def hybrid_search():

    chunks = pdf_loader()
    vectorstore = get_vectorstore(chunks)

    vector_search = vectorstore.as_retriever(
        search_type = "mmr",
        search_kwargs = {
            "k" : 5,
            "fetch_k" : 10,
            "lambda_mult": 0.25
        }
    )

    bm25_search = BM25Retriever.from_documents(
        documents = chunks,
        k = 5
    )

    ensemble_retriever = EnsembleRetriever(
        retrievers=[vector_search, bm25_search],
        weights=[0.7,0.3]
    )

    cohere_rerank = CohereRerank(
        model = "rerank-v4.0-pro",
        top_n = 6,
        cohere_api_key = COHERE_API_KEY
    )

    retriever = ContextualCompressionRetriever(
        base_compressor=cohere_rerank,
        base_retriever=ensemble_retriever
    )

    return retriever



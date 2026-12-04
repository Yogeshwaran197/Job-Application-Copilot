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


def get_vectorstor():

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





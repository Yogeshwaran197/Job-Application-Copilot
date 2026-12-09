import os
import json
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.prompts import MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser
from langgraph.graph import StateGraph, END, START
from typing import TypedDict, Dict, Literal
from pydantic import BaseModel, Field
from src.rag import hybrid_search
from src.mcp_client import job_tools
from src.rag import pdf_loader
from src.agents.FitAnalyst_agent import FitAnalyst_Agent
from src.agents.Writer_agent import writer_agent

load_dotenv()

class OrchestratorState(TypedDict):
    resume_text: str
    shortlisted_jobs: list
    selected_job: dict
    cover_letter: str

    
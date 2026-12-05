import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.prompts import MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser
from langgraph.graph import StateGraph, END, START
from typing import TypedDict, Dict, Literal
from pydantic import BaseModel, Field
from src.rag import hybrid_search
from src.mcp_client import JobTools

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
if not GROQ_API_KEY:
    raise ValueError("ERROR!, INVALID GROQ API KEY")


fit_llm = ChatGroq(
    model = "openai/gpt-oss-20b"
)

class Job(BaseModel):
    id: str
    title: str
    company: str
    description: str

class ScoredJob(BaseModel):
    score: int    
    reason: str

class AgentState(TypedDict):

    query : str
    resume : str
    jobs : list[dict]
    job_details : list[Job]
    shortlisted_jobs: list[ScoredJob]

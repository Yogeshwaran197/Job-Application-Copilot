from torch.onnx import TensorProtoDataType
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
from src.mcp_client import JobTools
from src.rag import pdf_loader
from src.agents.FitAnalyst_agent import FitAnalyst_Agent, JobMatch, AgentState


load_dotenv()

job_tools = JobTools()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
if not GROQ_API_KEY:
    raise ValueError("ERROR!, INVALID GROQ API KEY")


writer_llm = ChatGroq(
    model = "openai/gpt-oss-120b"
)

class Job(BaseModel):
    id: int
    title: str
    company: str
    description: str

class AgentState(TypedDict):

    shortlisted_jobs: list[JobMatch]
    selected_job: Job
    company_info: str  
    retrieve_evidence: str
    current_resume : str
    tailored_resume : str  
    cover_letter : str  

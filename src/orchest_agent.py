from langchain_community.document_loaders.notiondb import DATABASE_URL
import os
import json
from dotenv import load_dotenv
from langgraph.graph import StateGraph, END, START
from typing import TypedDict, Dict, Literal
from pydantic import BaseModel, Field
from langchain_groq import ChatGroq
from src.agents.FitAnalyst_agent import FitAnalyst_Agent
from src.agents.Writer_agent import writer_agent

load_dotenv()

DATABASE_URL = os.getenv(DATABASE_URL)
if not DATABASE_URL:
    raise ValueError("INVALID DATABASE URL")

class OrchestratorState(TypedDict):
    resume_text: str
    shortlisted_jobs: list
    selected_job: dict
    cover_letter: str






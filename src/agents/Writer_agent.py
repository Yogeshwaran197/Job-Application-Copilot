import os
import json
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langgraph.graph import StateGraph, END, START
from typing import TypedDict
from pydantic import BaseModel
from src.rag import hybrid_search, pdf_loader
from src.mcp_client import job_tools
from src.agents.FitAnalyst_agent import FitAnalyst_Agent, JobMatch


load_dotenv()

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


async def shortlisted_jobs(state : AgentState) :

    await job_tools.connect()
    chunks , resume_text = pdf_loader() 
  
    inputs = {
            "query": "",
            "resume_context": resume_text,
            "job_ids": [],
            "jobs": [],
            "job_details": [],
            "shortlisted_jobs": []

    }
    result = await FitAnalyst_Agent.ainvoke(inputs)

    for shortlisted_job in result["shortlisted_jobs"]:
        print(f"SHORTLISTED JOBS : \n {shortlisted_job}")

    return {"shortlisted_jobs": result["shortlisted_jobs"]}

    

if __name__ == "__main__":
    import asyncio
    print(asyncio.run(shortlisted_jobs({})))
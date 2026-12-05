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
from src.rag import pdf_loader

load_dotenv()

job_tools = JobTools()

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
    resume_context : str
    jobs : list[dict]
    job_details : list[Job]
    shortlisted_jobs: list[ScoredJob]



chunks , resume_text = pdf_loader()

def query_generator(state : AgentState) -> Dict:

    resume_text = state["resume_context"]

    QUERY_GENERATOR_PROMPT = """You are a job search assistant. Read the resume below and write ONE search query to find the best-fitting jobs for this candidate.

    Rules:
    - Output a single query of 2 to 4 words: the job title that best fits the candidate (for example "AI Engineer" or "Data Analyst").
    - Choose the title from the candidate's strongest skills, projects and experience, not from every skill listed.
    - Match the candidate's seniority. If the resume shows a student or fresher, include "intern" or "junior" only if it clearly fits.
    - Do not include location, company names, salary or full sentences.
    - Return only the query text, with no quotes and no explanation.

    Resume:
    {resume_context}
    """

    prompt = ChatPromptTemplate.from_messages([
        ("system", QUERY_GENERATOR_PROMPT),
        ("user", "here's the resume {resume_context}")
    ])

    chain =  prompt | fit_llm | StrOutputParser()

    result = chain.invoke({
        "resume_context" : resume_text
    })

    return {
        "query" : result
    }


async def search_jobs(state : AgentState) -> Dict:

    query =  state["query"]
    jobs = await job_tools.search_jobs(query)

    return {
        "jobs" : jobs
    }
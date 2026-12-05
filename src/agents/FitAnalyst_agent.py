from cohere.types import create_embed_job_response
from cohere.utils import get_job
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

class JobIds(BaseModel):
    ids: list[str]

class AgentState(TypedDict):

    query : str
    resume_context : str
    job_ids : JobIds 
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


fetch_llm = fit_llm.with_structured_output(JobIds)

async def fetch_job_details(state : AgentState) -> Dict:

    jobs = state["jobs"]

    job_details = []

    FETCH_DETAILS_PROMPT = """You are given raw job search results. Your task is to extract the id of each job so the full details can be fetched.
    Rules:
    - Return only the ids, exactly as they appear in the data. Never change, guess or invent an id.
    - Return at most {limit} ids, in the order they appear.
    - If a result has no id, skip it.

    Job search results:
    {jobs}
    """

    prompt = ChatPromptTemplate.from_messages([
        ("system",  FETCH_DETAILS_PROMPT),
        ("user", "here's the {jobs} and {limit}")
    ])

    chain = prompt | fetch_llm

    result = await chain.ainvoke({
        "limit" : 12,
        "jobs" : jobs
    })

    for id in result.ids:
        fetch_details = await job_tools.get_job(id)
        job_details.append(fetch_details)

    
    return {
        "job_details" : job_details
    }


compare_llm = fit_llm.with_structured_output(ScoredJob)

def match_jobs(state : AgentState) ->  Dict:

    COMPARE_JOBS_PROMPT = """You are a career fit analyst. Compare the jobs below against the candidate's resume and shortlist the ones that fit well.

    Rules:
    - Rank the shortlisted jobs from best fit to worst.
    - Score each job from 0 to 100 based on how well the candidate's skills, projects and experience match the job's requirements. Also consider seniority: do not rank a senior role highly for a fresher.
    - Give a reason of 1 to 2 sentences naming the specific skills that match and the main gap, if any.
    - Leave out jobs that are a poor fit.
    - Use only the information in the resume and the job descriptions. Do not assume skills the resume does not show.
    - Use each job's id exactly as given. Never change or invent an id.

    Resume:
    {resume_context}

    Jobs:
    {jobs}
"""

    prompt = ChatPromptTemplate.from_messages([
        ("system",  COMPARE_JOBS_PROMPT),
        ("user", "here's the {resume_context} and {jobs}")
    ])

    chain = prompt | compare_llm

    result = chain.invoke({
        "resume_context" : state["resume_context"],
        "jobs" : state["job_details"]
    })

    return {
        "shortlisted_jobs" : result
    }


graph =  StateGraph(AgentState)

graph.add_node("query_generator", query_generator)
graph.add_node("search_job", search_jobs)
graph.add_node("fetch_job_details", fetch_job_details)
graph.add_node("match_jobs", match_jobs)


graph.add_edge(START, "query_generator")
graph.add_edge("query_generator" , "search_jobs")
graph.add_edge("search_jobs", "fetch_job_details")
graph.add_edge("fetch_job_details", "match_jobs")
graph.add_edge("match_jobs" , END)


FitAnalyst_Agent = graph.compile()


if __name__ == "__main__":

    inputs =  {
        "query" : "",
        "resume_context" : resume_text,
        "job_ids" : [], 
        "jobs" : [],
        "job_details" : [],
        "shortlisted_jobs": []
    }

    result = FitAnalyst_Agent.invoke(
        input = inputs
    )

    print(f"Query : \n {result["query"]}")
    print(f"resume : \n {result["resume_context"]}")
    print(f"Finalized jobs : \n {result["shortlisted_jobs"]}")








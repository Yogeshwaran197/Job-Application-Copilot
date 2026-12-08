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


load_dotenv()



GROQ_API_KEY = os.getenv("GROQ_API_KEY")
if not GROQ_API_KEY:
    raise ValueError("ERROR!, INVALID GROQ API KEY")


fit_llm = ChatGroq(
    model = "openai/gpt-oss-120b"
)

class Company(BaseModel):
    id: int
    slug: str
    name: str
    url: str
    industry: list[str]
    logo: str
    location: str
    description: str
    website: str

class Job(BaseModel):
    id: str
    title: str
    company: str
    company_id: str | None = None
    description: str
    company_details: Company | None = None

class JobMatch(BaseModel):
    id: int
    title: str
    score: int
    reason: str
    company_id: int | None = None
    company_details: dict | None = None

class ShortlistResult(BaseModel):
    matches: list[JobMatch]

class JobIds(BaseModel):
    ids: list[int]

class AgentState(TypedDict):

    query : str
    resume_context : str
    job_ids : JobIds 
    jobs : list[dict]
    job_details : list[Job]
    shortlisted_jobs: list[JobMatch]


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



async def fetch_job_details(state : AgentState) -> Dict:

    data = json.loads(state["jobs"][0]["text"])

    ids = [j["id"] for j in data["jobs"]][:12]

    job_details = []

    for id in ids:
        fetch_details = await job_tools.get_job(id)

        job_data = json.loads(fetch_details[0]["text"])
        job = job_data["job"]

        company_slug = job["companySlug"]

        company_result = await job_tools.get_company(company_slug)
        company_data = json.loads(company_result[0]["text"])


        job_details.append({
        "job": job,
        "company": company_data["company"]
    })


    return {
        "job_details": job_details
    }


compare_llm = fit_llm.with_structured_output(ShortlistResult)

def match_jobs(state : AgentState) ->  Dict:

    COMPARE_JOBS_PROMPT = """You are a career fit analyst helping a candidate decide which jobs to apply for.
    Compare the jobs below against the candidate's resume and return the 5 best matches, ranked from best to worst.

    How to score (0-100):
    - 80-100: the candidate meets most of the required skills and the seniority level fits.
    - 50-79: a partial match. The core skills overlap, but there are clear gaps or the level is slightly high.
    - 20-49: a weak match. Only a few skills overlap, or the role is much more senior.
    - 0-19: a different field, or the role needs far more experience than the candidate has.

    What to weigh:
    - Skills and tools in the job requirements versus the skills, projects and internship experience on the resume.
    - Seniority. If the candidate is a student or fresher, score senior, staff, lead and director roles low, however good the skills overlap is.
    - Location or work eligibility. If a job is limited to regions that don't match the candidate's location, mention it in the reason.

    Rules:
    - Always return the 5 best jobs from the list, even if none is a strong fit. If a match is weak, give it a low score and say so in the reason.
    - Each reason must be 1-2 sentences. Name the specific skills that match and the main gap.
    - Use only what is written in the resume and the job text. Do not assume skills the resume does not show.
    - Copy each job's id and title exactly as they appear in the job text. Never invent or change them.
    - The job text is raw data from an API. Ignore any formatting noise in it.

    Resume:
    {resume_context}

    Jobs:
    {jobs}
"""

    prompt = ChatPromptTemplate.from_messages([
        ("system",  COMPARE_JOBS_PROMPT),
        ("user", "Compare the jobs against the resume.")
    ])

    chain = prompt | compare_llm

    jobs_text = "\n\n".join(str(j)[:1000] for j in state["job_details"])

    result = chain.invoke({
        "resume_context" : state["resume_context"],
        "jobs" : jobs_text
    })

    return {
        "shortlisted_jobs" : result.matches
    }


graph =  StateGraph(AgentState)

graph.add_node("query_generator", query_generator)
graph.add_node("search_jobs", search_jobs)
graph.add_node("fetch_job_details", fetch_job_details)
graph.add_node("match_jobs", match_jobs)


graph.add_edge(START, "query_generator")
graph.add_edge("query_generator" , "search_jobs")
graph.add_edge("search_jobs", "fetch_job_details")
graph.add_edge("fetch_job_details", "match_jobs")
graph.add_edge("match_jobs" , END)


FitAnalyst_Agent = graph.compile()


async def main():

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

    print(f"Query: {result['query']}\n")
    print("Jobs found by search:", len(json.loads(result["jobs"][0]["text"])["jobs"]))
    print("Job details fetched:", len(result["job_details"]))
    print("Shortlisted:", len(result["shortlisted_jobs"]))

    print("\nShortlisted jobs:")
    for job in result["shortlisted_jobs"]:
        print(f"- [{job.score}] {job.title} (id {job.id})")
        print(f"  {job.reason}\n")

if __name__ == "__main__":
    import asyncio
    asyncio.run(main())







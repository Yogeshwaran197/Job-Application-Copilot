import os
import json
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langgraph.graph import StateGraph, END, START
from typing import TypedDict, Dict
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

    query: list[str]
    selected_job: Job
    job_details: dict  
    retrieve_evidence: str
    current_resume : str
    tailored_resume : str  
    cover_letter : str  


async def fetch_company(state: AgentState) -> Dict:

    await job_tools.connect()
    chunks, resume_text = pdf_loader()

    inputs = {
        "query": "",
        "resume_context": resume_text,
        "job_ids": [],
        "jobs": [],
        "job_details": [],
        "shortlisted_jobs": []
    }

    result = await FitAnalyst_Agent.ainvoke(inputs)

    selected = result["shortlisted_jobs"][0]
    job_details = next(
        r for r in result["job_details"]
        if str(selected.id) in r[0]["text"]
    )

    return {
        "selected_job": selected,
        "job_details" : job_details
        }

    
async def query_generator(state : AgentState) -> Dict:

    query = state['query']
    selected_job = state["selected_job"]
    job_details = state["job_details"]["text"][:3000]

    EVIDENCE_QUERY_PROMPT = """Read the job below and write 3 search queries that capture its key requirements, so I can find matching parts of a candidate's resume.

    Rules:
    - Each query covers a different theme of the job (for example: core AI skills, tools and frameworks, responsibilities).
    - 4 to 8 words per query.
    - Use only skills, tools, technologies and responsibilities named in the job.
    - No company name, benefits, location or full sentences.
    - Return exactly 3 lines, one query per line, with no numbering, quotes or explanation.

    Job title: {title}

    Job details:
    {job_text}
    """

    prompt = ChatPromptTemplate.from_messages([
        ("system", EVIDENCE_QUERY_PROMPT),
        ("user", "write the query")
    ])

    chain =  prompt | writer_llm | StrOutputParser()

    response = await chain.ainvoke({
        "title":selected_job.title,
        "job_text": job_details
    })

    return {
        "query" : response
    }

def retrieve_evidence(state : AgentState) -> Dict:

    queries = state["query"]
    retriever = hybrid_search()

    seen, evidence =set(), []

    for q in queries:
        for doc in retriever.invoke(q):
            if not doc.page_content in seen:
                seen.add(doc.page_content)
                evidence.append(doc.page_content)
    
    retrieve_evdience = "\n\n".join(evidence)

    return {
        "retrieve_evdience" : retrieve_evdience
    }













if __name__ == "__main__":
    import asyncio
    async def main():
        state = await shortlisted_jobs({})
        result = await fetch_company_details(state)
        print(result)
    

    asyncio.run(main())
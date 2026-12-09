
import os
import json
import asyncio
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


chunks, resume_text = pdf_loader()

async def fetch_company(state: AgentState) -> Dict:

    await job_tools.connect()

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
    job_details = state["job_details"][0]["text"][:3000]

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
        "query" : [q.strip() for q in response.split("\n") if q.strip()]
    }

def retrieve_evidence(state : AgentState) -> Dict:

    queries = state["query"]
    retriever = hybrid_search(chunks)

    seen, evidence =set(), []

    for q in queries:
        for doc in retriever.invoke(q):
            if not doc.page_content in seen:
                seen.add(doc.page_content)
                evidence.append(doc.page_content)
    
    retrieve_evidence = "\n\n".join(evidence)

    return {
        "retrieve_evdience" : retrieve_evidence
    }

async def tailor_resume(state : AgentState) -> AgentState:

    current_resume = state["current_resume"]
    selected_job = state["selected_job"]
    evidence = state["retrieve_evidence"]
    job_details = state["job_details"][0]["text"][:3000]

    TAILOR_RESUME_PROMPT = """You are a resume writer. Rewrite the candidate's experience as resume bullet points tailored to the job below.

    Rules:
    - Write 5 to 6 bullet points, each one line (under 25 words), starting with a strong action verb.
    - Use ONLY facts found in the candidate's resume or the relevant experience. Never add skills, tools, numbers, results or projects that are not written there.
    - Put first the experience that best matches the job's requirements.
    - Use the job's own keywords (for example "LLM agents" or "RAG") only where the candidate's experience really covers them.
    - Keep any numbers and results exactly as written in the resume.
    - If the candidate lacks a requirement, do not mention it. Do not pretend.
    - Return only the bullet points, with no heading and no explanation.

    Job title: {title}

    Job details:
    {job_text}

    Relevant experience:
    {evidence}

    Candidate's full resume:
    {resume}
    """

    prompt = ChatPromptTemplate.from_messages([
        ("system", TAILOR_RESUME_PROMPT),
        ("user", "Write the tailored bullet points.")
    ])

    chain =  prompt | writer_llm | StrOutputParser()

    response = await chain.ainvoke({
        "title":selected_job.title,
        "job_text": job_details,
        "evidence": evidence,
        "resume": current_resume
    })

    return {
        "tailored_resume" : response
    }


async def draft_letter(state : AgentState) -> Dict:

    COVER_LETTER_PROMPT = """You are writing a cover letter for a job applicant.

    Rules:
    - 200 to 250 words, in 3 short paragraphs: why this role and company, the strongest matching experience, and a brief closing.
    - Use ONLY facts found in the tailored resume points or the candidate's resume. Never invent skills, tools, numbers, projects or experience.
    - Mention the company by name and refer to one or two specifics from the company details, if they are provided. If the company details are empty or unclear, skip them. Do not guess.
    - Show how 2 or 3 of the candidate's real projects or experiences match the job's requirements. Do not repeat the bullet points word for word.
    - If the candidate is a student or fresher, say so honestly and focus on projects, internships and learning speed.
    - Tone: professional, direct, enthusiastic. No clichés like "I am writing to express my interest" or "passionate team player".
    - Start with "Dear Hiring Team," and end with "Sincerely," followed by the candidate's name from the resume.
    - Return only the letter, with no heading and no explanation.

    Job title: {title}

    Job details:
    {job_text}


    Tailored resume points:
    {tailored}

    Candidate's resume:
    {resume}
    """

    prompt = ChatPromptTemplate.from_messages([
        ("system", COVER_LETTER_PROMPT),
        ("user", "Write the cover letter.")
    ])

    chain = prompt | writer_llm | StrOutputParser()

    result = await chain.ainvoke({
        "title": state["selected_job"].title,
        "job_text": state["job_details"][0]["text"][:2000],
        "tailored": state["tailored_resume"],
        "resume": state["current_resume"],
    })

    return {"cover_letter": result}


graph = StateGraph(AgentState)

graph.add_node("fetch_company", fetch_company)
graph.add_node("query_generator", query_generator)
graph.add_node("retrieve_evidence", retrieve_evidence)
graph.add_node("tailor_resume", tailor_resume)
graph.add_node("draft_letter", draft_letter)

graph.add_edge(START, "fetch_company")
graph.add_edge("fetch_company", "query_generator")
graph.add_edge("query_generator", "retrieve_evidence")
graph.add_edge("retrieve_evidence", "tailor_resume")
graph.add_edge("tailor_resume", "draft_letter")
graph.add_edge("draft_letter", END)

writer_agent = graph.compile()



if __name__ == "__main__":


    async def main():


        inputs = {
            "query": [],
            "selected_job": {},
            "job_details": {}, 
            "retrieve_evidence": "",
            "current_resume": resume_text,
            "tailored_resume": "",  
            "cover_letter" : ""
        }

        result =  await writer_agent.ainvoke(inputs)

        print("=" * 60)
        print("Writer Agent")
        print("=" * 60)

        print(f"\n Tailor resume : {result["tailored_resume"]}")
        print(f"\n Cover letter : {result["cover_letter"]}")

    print(asyncio.run(main()))
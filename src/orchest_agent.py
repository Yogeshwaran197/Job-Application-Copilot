from typing import TypedDict

class ParentState(TypedDict):
    job_description: str
    fit_report: str     
    approved: bool
    final_letter: str

class FitAnalystState(TypedDict):
    job_description: str  
    fit_report: str        
    requirements: list[str]
    evidence: str


class WriterState(TypedDict):
    report: str           
    letter: str            
    draft: str
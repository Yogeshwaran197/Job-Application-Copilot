
from cohere.types import chat_tool_call_delta_event_delta_message_tool_calls_function
import asyncio
import os
import json
from langchain_mcp_adapters.client import MultiServerMCPClient
from dotenv import load_dotenv

load_dotenv()

class  JobTools():

 
    def __init__(self):
        self.client = MultiServerMCPClient(
        {
            "jobicy": {
                "transport": "http",
                "url": "https://jobicy.com/mcp",
            }
        }
    )

        self.tool_map = {}


    async def connect(self):
        tools = await self.client.get_tools()
        print("Available tools:", [t.name for t in tools])
        self.tool_map = {t.name: t for t in tools}
        print("Registered tools:", list(self.tool_map.keys()))
        if "search_jobs" not in self.tool_map:
            raise ValueError("search_jobs tool not found in MCP server")

    async def search_jobs(self, query):
        return await self.tool_map["search_jobs"].ainvoke({
            "query" : query
        })

    async def get_job(self, job_id):
        return await self.tool_map["get_job"].ainvoke({
            "id" : job_id
        })
    
    async def get_company(self,  company_name):
        return await self.tool_map["get_company"].ainvoke({
            "company_slug" : company_name
    })


    
job_tools = JobTools()

async def main():
  
    await job_tools.connect()

    result = await job_tools.search_jobs("AI Engineer")
    print(result)

if __name__ ==  "__main__":
    asyncio.run(main())
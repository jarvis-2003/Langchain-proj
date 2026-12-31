from langchain_core.prompts import PromptTemplate
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

load_dotenv()

from langchain.agents import create_agent
from langchain.tools import tool
from langchain_core.messages import HumanMessage

from tavily import TavilyClient

tavily = TavilyClient()


@tool
def search(query: str) -> str:
    """
    Tool that searches over the internet
    Args:
        query: The Query to search for
        Returns: The Search result
    """
    
    print(f"Searching for the {query}")
    return tavily.search(query=query)

llm = ChatOpenAI(
        model="/home/Qwen3-Coder-30B-A3B-Instruct-Q4_1.gguf",
        base_url="http://127.0.0.1:9931/v1",
        api_key="not-needed",
        temperature=0.2,
        use_responses_api=False,
        timeout=600,
        max_retries=0,
    )
tools = [search]
agent = create_agent(model=llm,tools=tools)

def main():
    result = agent.invoke({"messages":HumanMessage(content="i want three job posting for ai engineer that contains the langchain skill in the area like linked in and list there details")})
    print(result)
    
main()
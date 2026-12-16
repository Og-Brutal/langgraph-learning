from langgraph.graph import StateGraph, START, END
from typing import TypedDict, Annotated
from langchain_core.messages import BaseMessage, HumanMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph.message import add_messages
from dotenv import load_dotenv
from langgraph.prebuilt import ToolNode, tools_condition
from langchain_core.tools import tool
from langchain_community.tools import DuckDuckGoSearchRun
import sqlite3
import requests
import os 
load_dotenv()
API_KEY=os.getenv("ALPHA_VANTAGE_API_KEY")

@tool
def calculator(firstnumber : float, secondnumber : float, operation : str) -> float:
    """Perform a basic arithmetic operation on two numbers.

    Args:
        firstnumber: The first number.
        secondnumber: The second number.
        operation: One of 'add', 'subtract', 'multiply', or 'divide'.

    Returns:
        The result of the operation.
    """

    operation = operation.lower().strip()

    if operation == "add":
        return firstnumber + secondnumber
    elif operation == "subtract":
        return firstnumber - secondnumber
    elif operation == "multiply":
        return firstnumber * secondnumber
    elif operation == "divide":
        if secondnumber == 0:
            raise ValueError("Zero se divide nahi kar sakte")
        return firstnumber / secondnumber
    else:
        raise ValueError(f"Invalid operation: {operation}")


@tool
def get_stock_price(symbol: str) -> dict:
    """
    Fetch latest stock price for a given symbol (e.g. 'AAPL', 'TSLA')
    using Alpha Vantage with API key in the URL.
    """
    url = f"https://www.alphavantage.co/query?function=GLOBAL_QUOTE&symbol={symbol}&apikey={API_KEY}"
    r = requests.get(url)
    return r.json()

searchTool=DuckDuckGoSearchRun(region="us-en")

tools=[calculator,searchTool,get_stock_price]



llm = ChatGoogleGenerativeAI(
    model="gemini-3.1-flash-lite",
    temperature=0.8
)

llm_with_tools=llm.bind_tools(tools)

class ChatState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]

def chat_node(state: ChatState):
    messages = state['messages']
    response = llm_with_tools.invoke(messages)
    return {"messages": [response]}


# connection

conn= sqlite3.connect(database="chatbot",check_same_thread=False)
# Checkpointer
checkpointer = SqliteSaver(conn)

graph = StateGraph(ChatState)
graph.add_node("chat_node", chat_node)
graph.add_node("tools", ToolNode(tools))
graph.add_edge(START, "chat_node")
graph.add_conditional_edges("chat_node",tools_condition)
graph.add_edge("tools","chat_node")

chatbot = graph.compile(checkpointer=checkpointer)


title_conn = sqlite3.connect("chatbot.db", check_same_thread=False)
title_conn.execute(
    "CREATE TABLE IF NOT EXISTS thread_titles (thread_id TEXT PRIMARY KEY, title TEXT)"
)

def save_title(thread_id, title):
    with title_conn:   # commits automatically
        title_conn.execute(
            "INSERT OR REPLACE INTO thread_titles VALUES (?, ?)", (thread_id, title)
        )

def load_titles():
    return dict(title_conn.execute("SELECT thread_id, title FROM thread_titles"))



def retrieve_all_threads():
    all_threads = {}
    for checkpoint in reversed(list(checkpointer.list(None))):   # oldest first
        all_threads[checkpoint.config["configurable"]["thread_id"]] = None

    return list(all_threads)   # in order of each chat's first message

llm=ChatGoogleGenerativeAI(
    model="gemini-3.1-flash-lite",
    temperature=0.7
)
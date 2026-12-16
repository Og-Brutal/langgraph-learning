from langgraph.graph import StateGraph, START, END
from typing import TypedDict, Annotated
from langchain_core.messages import BaseMessage, HumanMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph.message import add_messages
from dotenv import load_dotenv
from langgraph.prebuilt import tool_node, tools_condition
from langchain_core.tools import tool
from langchain_community.tools import DuckDuckGoSearchRun
import sqlite3
load_dotenv()

llm = ChatGoogleGenerativeAI(
    model="gemini-3.1-flash-lite",
    temperature=0.8
)

class ChatState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]

def chat_node(state: ChatState):
    messages = state['messages']
    response = llm.invoke(messages)
    return {"messages": [response]}


# connection

conn= sqlite3.connect(database="chatbot",check_same_thread=False)
# Checkpointer
checkpointer = SqliteSaver(conn)

graph = StateGraph(ChatState)
graph.add_node("chat_node", chat_node)
graph.add_edge(START, "chat_node")
graph.add_edge("chat_node", END)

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
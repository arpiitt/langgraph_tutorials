from langgraph.graph import StateGraph, START
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_community.tools import DuckDuckGoSearchRun
from typing import TypedDict,Annotated
from langchain_core.messages import BaseMessage, HumanMessage
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from langchain_core.tools import tool
import asyncio
from langchain_mcp_adapters.client import MultiServerMCPClient

# Load environment variables (e.g., OPENAI_API_KEY)
load_dotenv() 

# Initialize the LLM
# You can change the model name to "gpt-3.5-turbo", "gpt-4o", etc.
llm = ChatOpenAI(model="gpt-4o")

# -------------------
# MCP (Model Context Protocol) Setup
# -------------------
# MCP allows the LLM to connect to external "servers" that provide tools.
# This client connects to two servers:
# 1. A local "math" server running via stdio (command line).
# 2. A remote "expense" server via HTTP.

# IMPORTANT: You must update the paths below to match your local setup!
client = MultiServerMCPClient(
    {
        "arith": {
            "transport": "stdio",
            "command": "python3",
            # UPDATE THIS PATH to point to your local mcp-math-server/main.py file
            "args": ["/path/to/your/mcp-math-server/main.py"],
        },
        "expense": {
            "transport": "streamable_http",  # if this fails, try "sse"
            "url": "https://splendid-gold-dingo.fastmcp.app/mcp"
        }
    }
)


# -------------------
# State Definition
# -------------------
class ChatState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]


async def build_graph():
    # Fetch tools from the connected MCP servers
    print("Connecting to MCP servers and fetching tools...")
    tools = await client.get_tools()
    print(f"Found {len(tools)} tools from MCP servers.")

    # Bind the tools to the LLM
    llm_with_tools = llm.bind_tools(tools)

    # -------------------
    # Node Definitions
    # -------------------
    async def chat_node(state: ChatState):
        messages = state["messages"]
        response = await llm_with_tools.ainvoke(messages)
        return {'messages': [response]}

    tool_node = ToolNode(tools)

    # -------------------
    # Graph Construction
    # -------------------
    graph = StateGraph(ChatState)

    graph.add_node("chat_node", chat_node)
    graph.add_node("tools", tool_node)

    graph.add_edge(START, "chat_node")
    graph.add_conditional_edges("chat_node", tools_condition)
    graph.add_edge("tools", "chat_node")

    chatbot = graph.compile()

    return chatbot

async def main():
    chatbot = await build_graph()

    # Determine a query. You can change this to test different tools.
    user_query = "Give me all my expenses for the month of Nov from 1 Nov to 30 Nov"
    print(f"\nUser: {user_query}")

    # Invoke the graph
    result = await chatbot.ainvoke({"messages": [HumanMessage(content=user_query)]})

    print(f"\nBot: {result['messages'][-1].content}")

if __name__ == '__main__':
    asyncio.run(main())
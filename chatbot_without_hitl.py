# backend.py

from langgraph.graph import StateGraph, START, END
from typing import TypedDict, Annotated
from langchain_core.messages import BaseMessage, HumanMessage
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from langchain_core.tools import tool
from dotenv import load_dotenv
import requests

# Load environment variables (like OPENAI_API_KEY) from the .env file
load_dotenv()

# -------------------
# 1. Initialize the Language Model (LLM)
# -------------------
# We are using OpenAI's generic chat model here.
# You can change this to any other model supported by LangChain (e.g., Anthropic, VertexAI).
llm = ChatOpenAI()

# -------------------
# 2. Define Tools
# -------------------
# Tools are functions that the LLM can decide to "call" to get outside information or perform actions.

@tool
def get_stock_price(symbol: str) -> dict:
    """
    Fetch latest stock price for a given symbol (e.g. 'AAPL', 'TSLA') 
    using Alpha Vantage with API key in the URL.
    """
    # This URL uses a demo API key. In a real app, you should use your own key from an environment variable.
    url = (
        "https://www.alphavantage.co/query"
        f"?function=GLOBAL_QUOTE&symbol={symbol}&apikey=C9PE94QUEW9VWGFM"
    )
    r = requests.get(url)
    return r.json()


@tool
def purchase_stock(symbol: str, quantity: int) -> dict:
    """
    Simulate purchasing a given quantity of a stock symbol.

    NOTE: This is a mock implementation:
    - No real brokerage API is called.
    - It simply returns a confirmation payload to tell the user it "worked".
    """
    return {
        "status": "success",
        "message": f"Purchase order placed for {quantity} shares of {symbol}.",
        "symbol": symbol,
        "quantity": quantity,
    }


# List of tools we want to give the chatbot access to
tools = [get_stock_price, purchase_stock]

# We "bind" the tools to the LLM. This tells the model: "Hey, you have these functions available if you need them."
llm_with_tools = llm.bind_tools(tools)

# -------------------
# 3. Define the State
# -------------------
# The "State" is the memory of the conversation. 
# It keeps track of all messages exchanged between the human and the AI.
class ChatState(TypedDict):
    # 'add_messages' is a specialized reducer that appends new messages to the existing list
    # rather than overwriting the whole list.
    messages: Annotated[list[BaseMessage], add_messages]

# -------------------
# 4. Define Nodes
# -------------------
# Nodes are the workers in our graph. Each node does a specific job.

def chat_node(state: ChatState):
    """
    This is the main chatbot node. It takes the current conversation history (state),
    sends it to the LLM, and returns the LLM's response.
    """
    messages = state["messages"]
    # The LLM decides whether to send a text reply or ask to run a tool
    response = llm_with_tools.invoke(messages)
    # We return the new message, which will be added to the state
    return {"messages": [response]}

# The ToolNode is a pre-built node from LangGraph that knows how to execute the tools we defined.
tool_node = ToolNode(tools)

# -------------------
# 5. Define Checkpointer (Memory)
# -------------------
# A checkpointer saves the state of the graph at every step. 
# MemorySaver saves it in RAM (it will be lost if you restart the script).
# For production, you'd use a database checkpointer (like SqliteSaver or PostgresSaver).
memory = MemorySaver()

# -------------------
# 6. Build the Graph
# -------------------
# We initialize the graph with our State definition.
graph = StateGraph(ChatState)

# Add our nodes to the graph
graph.add_node("chat_node", chat_node)
graph.add_node("tools", tool_node)

# Add edges (connections) between nodes
# START -> chat_node: When the graph starts, go immediately to the chat node.
graph.add_edge(START, "chat_node")

# Conditional Edge: After the chat node runs, where should we go next?
# tools_condition checks: "Did the LLM ask to run a tool?"
# - If YES: Go to "tools" node.
# - If NO: Stop (END).
graph.add_conditional_edges("chat_node", tools_condition)

# After the tools run, always go back to the chat node so the LLM can see the tool output and respond to the user.
graph.add_edge("tools", "chat_node")

# Compile the graph. This creates the runnable "machine".
chatbot = graph.compile(checkpointer=memory)

# -------------------
# 7. Run the Chatbot (CLI Loop)
# -------------------
if __name__ == "__main__":
    print("📈 Stock Bot with Tools (get_stock_price, purchase_stock)")
    print("Type 'exit' to quit.\n")

    # We need a thread_id to identify this specific conversation session.
    # Since we are using MemorySaver, this keeps the conversation context in RAM for this run.
    thread_id = "demo-thread"

    while True:
        user_input = input("You: ")
        if user_input.lower().strip() in {"exit", "quit"}:
            print("Goodbye!")
            break

        # Create the initial state with the user's new message
        state = {"messages": [HumanMessage(content=user_input)]}

        # Run the graph!
        # config helps us track the thread (conversation history)
        result = chatbot.invoke(
            state,
            config={"configurable": {"thread_id": thread_id}},
        )

        # The result contains the final state. We grab the last message to show the user.
        messages = result["messages"]
        last_msg = messages[-1]
        print(f"Bot: {last_msg.content}\n")

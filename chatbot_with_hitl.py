# backend.py

from langgraph.graph import StateGraph, START
from typing import TypedDict, Annotated
from langchain_core.messages import BaseMessage, HumanMessage
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from langchain_core.tools import tool
from langgraph.types import interrupt, Command
from dotenv import load_dotenv
import requests

# Load environment variables
load_dotenv()

# -------------------
# 1. Initialize the Language Model (LLM)
# -------------------
llm = ChatOpenAI()

# -------------------
# 2. Define Tools
# -------------------
@tool
def get_stock_price(symbol: str) -> dict:
    """
    Fetch latest stock price for a given symbol (e.g. 'AAPL', 'TSLA') 
    using Alpha Vantage with API key in the URL.
    """
    # Note: In a real app, use environment variables for keys!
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

    HUMAN-IN-THE-LOOP:
    Before confirming the purchase, this tool will INTERRUPT execution.
    It pauses the graph so a human can approve or reject the action.
    """
    # 'interrupt' pauses the graph immediately.
    # The string argument is passed to the outside world (so the UI or CLI knows what to ask the user).
    # The graph stops here and saves its state. It will resume ONLY when we tell it to.
    decision = interrupt(f"Approve buying {quantity} shares of {symbol}? (yes/no)")

    # When the graph resumes, the 'decision' variable will hold whatever the human typed.
    if isinstance(decision, str) and decision.lower() == "yes":
        return {
            "status": "success",
            "message": f"Purchase order placed for {quantity} shares of {symbol}.",
            "symbol": symbol,
            "quantity": quantity,
        }
    
    else:
        return {
            "status": "cancelled",
            "message": f"Purchase of {quantity} shares of {symbol} was declined by human.",
            "symbol": symbol,
            "quantity": quantity,
        }


tools = [get_stock_price, purchase_stock]
llm_with_tools = llm.bind_tools(tools)

# -------------------
# 3. Define State
# -------------------
class ChatState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]

# -------------------
# 4. Define Nodes
# -------------------
def chat_node(state: ChatState):
    """LLM node that may answer or request a tool call."""
    messages = state["messages"]
    response = llm_with_tools.invoke(messages)
    return {"messages": [response]}

tool_node = ToolNode(tools)

# -------------------
# 5. Define Checkpointer
# -------------------
# MemorySaver is crucial here! We need to save the state so we can PAUSE and RESUME later.
memory = MemorySaver()

# -------------------
# 6. Build Graph
# -------------------
graph = StateGraph(ChatState)
graph.add_node("chat_node", chat_node)
graph.add_node("tools", tool_node)

graph.add_edge(START, "chat_node")

graph.add_conditional_edges("chat_node", tools_condition)
graph.add_edge("tools", "chat_node")

chatbot = graph.compile(checkpointer=memory)

# -------------------
# 7. Run Chatbot with Human-in-the-Loop
# -------------------
if __name__ == "__main__":
    
    # We MUST use a thread_id to persist the conversation across pauses.
    thread_id = "demo-thread"
    print("🤖 HITL Stock Bot: I will ask for approval before buying.")

    while True:
        user_input = input("You: ")
        if user_input.lower().strip() in {"exit", "quit"}:
            print("Goodbye!")
            break

        # Standard initial state
        state = {"messages": [HumanMessage(content=user_input)]}

        # Run the graph. It runs until it hits an interrupt OR finishes.
        result = chatbot.invoke(
            state,
            config={"configurable": {"thread_id": thread_id}},
        )

        # CHECK FOR INTERRUPTS
        # If the graph stopped because of 'interrupt()', result will contain special metadata.
        # Note: In newer LangGraph versions, we might catch a GraphInterrupt exception or check snapshot state,
        # but here we rely on the tool execution pausing and the framework handling it.
        # Actually, standard 'invoke' returns the final state. If interrupted, it might return the state at the pause.
        # Let's check the snapshot to see if we are pending user input.
        
        # However, the tutorial code pattern here assumes 'result' returns partially, 
        # or we check the state. Let's stick to the pattern shown in the original file 
        # but explain it clearly. In the original file, it checked `result.get("__interrupt__")`. 
        # This is specific to how the tutorial was set up or older versions. 
        # For this file, I will keep the original logic but explain what it's doing.
        
        interrupts = result.get("__interrupt__", [])

        if interrupts:
            # We found an interrupt!
            prompt_to_human = interrupts[0].value
            print(f"🛑 HITL REQUEST: {prompt_to_human}")
            decision = input("Your decision: ").strip().lower()

            # RESUME THE GRAPH
            # We use Command(resume=decision) to send the human's answer back to the 'interrupt()' function calls.
            result = chatbot.invoke(
                Command(resume=decision),
                config={"configurable": {"thread_id": thread_id}},
            )

        # Get the latest message from the assistant
        messages = result["messages"]
        last_msg = messages[-1]
        print(f"Bot: {last_msg.content}\n")

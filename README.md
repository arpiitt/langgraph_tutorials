# LangGraph Tutorial Repository

Welcome! This repository contains tutorial code for learning **LangGraph**, a library for building stateful, multi-actor applications with LLMs.

The code has been updated with detailed, "humanised" comments to help beginners understand the core concepts like **Nodes**, **Edges**, **State**, and **Checkpointers**.

## 🚀 Getting Started

Follow these steps to set up your environment and run the examples.

### 1. Prerequisites
- Python 3.10 or higher.
- An OpenAI API Key (or another LLM provider).
- (Optional) An Alpha Vantage API Key for the stock tools (you can use the demo key in the code for limited testing, but it's recommended to get your own).

### 2. Installation

1.  **Clone the repository** (if you haven't already):
    ```bash
    git clone https://github.com/your-username/langgraph-tutorials.git
    cd langgraph-tutorials
    ```

2.  **Create a Virtual Environment** (Recommended):
    It's best practice to keep dependencies isolated.
    ```bash
    python -m venv venv
    source venv/bin/activate  # On Windows use `venv\Scripts\activate`
    ```

3.  **Install Dependencies**:
    ```bash
    pip install -r requirements.txt
    ```

### 3. Configuration

You need to set up environment variables so the code can access your API keys.

1.  **Create a `.env` file** in the root directory:
    ```bash
    touch .env
    ```

2.  **Add your keys** to the `.env` file:
    Open `.env` in a text editor and add the following lines:
    ```env
    OPENAI_API_KEY=sk-...your-openai-key-here...
    # Optional: If you want to use the stock tools reliably
    ALPHAVANTAGE_API_KEY=your-key-here
    TAVILY_API_KEY=... # If required for search tools
    ```

### 4. Running the Tutorials

#### 🤖 Basic Chatbot (No Human-in-the-Loop)
This script demonstrates a simple chatbot that can use tools (Stock Price, Purchase Stock) autonomously.
```bash
python chatbot_without_hitl.py
```
- **What to learn**: Look at how `StateGraph` is built and how `tools_condition` automatically decides whether to call a tool or reply to you.

#### 🛑 Chatbot with Human-in-the-Loop (HITL)
This script shows how to **pause** the AI before it executes a sensitive action (like buying stock) and wait for your approval.
```bash
python chatbot_with_hitl.py
```
- **What to learn**: Pay attention to the `interrupt` function and how `Command(resume=...)` is used to send your decision back to the graph.

#### 🔌 Model Context Protocol (MCP) Demo
This script (`12_mcp.py`) demonstrates how to connect LangGraph to external tools via the **Model Context Protocol**.
```bash
# PREREQUISITE: You need to set up local MCP servers (see 12_mcp.py comments)
python 12_mcp.py
```
> [!IMPORTANT]
> You **MUST** edit `12_mcp.py` to point to the correct paths on your computer for the local MCP servers. Look for the `client = MultiServerMCPClient(...)` section in the code.

---

## ⚙️ How to Change the Model

By default, the scripts are configured to use OpenAI. If you want to use a different model (e.g., GPT-4o, GPT-3.5) or a different provider (Anthropic, Google Vertex, etc.), follow these steps:

1.  **Open the python file** (e.g., `chatbot_without_hitl.py`).
2.  **Locate the LLM initialization**:
    ```python
    # -------------------
    # 1. Initialize the Language Model (LLM)
    # -------------------
    llm = ChatOpenAI()  # Defaults to gpt-3.5-turbo usually
    ```
3.  **Change it**:
    ```python
    # To use a specific OpenAI model:
    llm = ChatOpenAI(model="gpt-4o")

    # To use Anthropic (requires `pip install langchain-anthropic` and ANTHROPIC_API_KEY):
    from langchain_anthropic import ChatAnthropic
    llm = ChatAnthropic(model="claude-3-5-sonnet-20240620")
    ```

## 📚 Notebooks
The `*.ipynb` files contain step-by-step tutorials. You can run them using Jupyter:
```bash
pip install jupyter
jupyter notebook
```
Then open any `.ipynb` file in your browser.

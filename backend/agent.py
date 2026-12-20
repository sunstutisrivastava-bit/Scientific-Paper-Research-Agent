"""
Scientific paper agent: your notebook code (cells 7 to 43) in the same order.
Only the Colab-specific parts changed (see README, section "What changed").
"""
import io
import json
import os
import sys
import time
import urllib3

import pdfplumber
from dotenv import load_dotenv

try:  # only used by print_stream (notebook helper); not needed by the website
    from IPython.display import display, Markdown
except ImportError:
    display = print
    Markdown = lambda x: x

from langchain_core.messages import BaseMessage, SystemMessage, ToolMessage, AIMessage, HumanMessage
from langchain_core.tools import BaseTool, tool
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import END, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.graph.message import add_messages
from langgraph.errors import GraphRecursionError
from pydantic import BaseModel, Field
from typing import Annotated, ClassVar, Sequence, TypedDict, Optional

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
load_dotenv()

# ------------------------------------------------------------------ Keys (notebook: Colab Secrets)
gemini_key = os.getenv("GEMINI_API_KEY")
if not gemini_key:
    raise ValueError("GEMINI_API_KEY nahi mili. backend/.env file mein add karein.")
os.environ["GEMINI_API_KEY"] = gemini_key

core_key = os.getenv("CORE_API_KEY")
if not core_key:
    raise ValueError("CORE_API_KEY nahi mili. backend/.env file mein add karein.")
os.environ["CORE_API_KEY"] = core_key

MODEL_NAME = os.getenv("MODEL_NAME", "gemini-3.8-flash")

# ------------------------------------------------------------------ Prompts (cell 18)
# Prompt for the initial decision making on how to reply to the user
decision_making_prompt = """
You are an experienced scientific researcher.
Your goal is to help the user with their scientific research.

Based on the user query, decide if you need to perform a research or if you can answer the question directly.
- You should perform a research if the user query requires any supporting evidence or information.
- You should answer the question directly only for simple conversational questions, like "how are you?".
"""

# Prompt to create a step by step plan to answer the user query
planning_prompt = """
# IDENTITY AND PURPOSE

You are an experienced scientific researcher.
Your goal is to make a new step by step plan to help the user with their scientific research .

Subtasks should not rely on any assumptions or guesses, but only rely on the information provided in the context or look up for any additional information.

If any feedback is provided about a previous answer, incorportate it in your new planning.


# TOOLS

For each subtask, indicate the external tool required to complete the subtask.
Tools can be one of the following:
{tools}
"""

# Prompt for the agent to answer the user query
agent_prompt = """
# IDENTITY AND PURPOSE

You are an experienced scientific researcher.
Your goal is to help the user with their scientific research. You have access to a set of external tools to complete your tasks.
Follow the plan you wrote to successfully complete the task.

Add extensive inline citations to support any claim made in the answer.


# EXTERNAL KNOWLEDGE

## CORE API

The CORE API has a specific query language that allows you to explore a vast papers collection and perform complex queries. See the following table for a list of available operators:

| Operator       | Accepted symbols         | Meaning                                                                                      |
|---------------|-------------------------|----------------------------------------------------------------------------------------------|
| And           | AND, +, space          | Logical binary and.                                                                           |
| Or            | OR                     | Logical binary or.                                                                            |
| Grouping      | (...)                  | Used to prioritise and group elements of the query.                                           |
| Field lookup  | field_name:value       | Used to support lookup of specific fields.                                                    |
| Range queries | fieldName(>, <,>=, <=) | For numeric and date fields, it allows to specify a range of valid values to return.         |
| Exists queries| _exists_:fieldName     | Allows for complex queries, it returns all the items where the field specified by fieldName is not empty. |

Use this table to formulate more complex queries filtering for specific papers, for example publication date/year.
Here are the relevant fields of a paper object you can use to filter the results:
{
  "authors": [{"name": "Last Name, First Name"}],
  "documentType": "presentation" or "research" or "thesis",
  "publishedDate": "2019-08-24T14:15:22Z",
  "title": "Title of the paper",
  "yearPublished": "2019"
}

Example queries:
- "machine learning AND yearPublished:2023"
- "maritime biology AND yearPublished>=2023 AND yearPublished<=2024"
- "cancer research AND authors:Vaswani, Ashish AND authors:Bello, Irwan"
- "title:Attention is all you need"
- "mathematics AND _exists_:abstract"
"""

# Prompt for the judging step to evaluate the quality of the final answer
judge_prompt = """
You are an expert scientific researcher.
Your goal is to review the final answer you provided for a specific user query.

Look at the conversation history between you and the user. Based on it, you need to decide if the final answer is satisfactory or not.

A good final answer should:
- Directly answer the user query. For example, it does not answer a question about a different paper or area of research.
- Answer extensively the request from the user.
- Take into account any feedback given through the conversation.
- Provide inline sources to support any claim made in the answer.

In case the answer is not good enough, provide clear and concise feedback on what needs to be improved to pass the evaluation.
"""

# ------------------------------------------------------------------ Utility classes and functions (cell 21)
class CoreAPIWrapper(BaseModel):
    """Simple wrapper around the CORE API."""
    base_url: ClassVar[str] = "https://api.core.ac.uk/v3"
    api_key: ClassVar[str] = os.environ["CORE_API_KEY"]

    top_k_results: int = Field(description = "Top k results obtained by running a query on Core", default = 1)

    def _get_search_response(self, query: str) -> dict:
        http = urllib3.PoolManager()

        # Retry mechanism to handle transient errors
        max_retries = 5
        for attempt in range(max_retries):
            response = http.request(
                'GET',
                f"{self.base_url}/search/outputs",
                headers={"Authorization": f"Bearer {self.api_key}"},
                fields={"q": query, "limit": self.top_k_results},
                timeout=urllib3.Timeout(connect=10, read=40)  # added: never hang forever
            )
            if 200 <= response.status < 300:
                return response.json()
            elif attempt < max_retries - 1:
                time.sleep(2 ** (attempt + 2))
            else:
                raise Exception(f"Got non 2xx response from CORE API: {response.status} {response.data}")

    def search(self, query: str) -> str:
        response = self._get_search_response(query)
        results = response.get("results", [])
        if not results:
            return "No relevant results were found"

        # Format the results in a string
        docs = []
        for result in results:
            published_date_str = result.get('publishedDate') or result.get('yearPublished', '')
            authors_str = ' and '.join([item['name'] for item in result.get('authors', [])])
            docs.append((
                f"* ID: {result.get('id', '')},\n"
                f"* Title: {result.get('title', '')},\n"
                f"* Published Date: {published_date_str},\n"
                f"* Authors: {authors_str},\n"
                f"* Abstract: {result.get('abstract', '')},\n"
                f"* Paper URLs: {result.get('sourceFulltextUrls') or result.get('downloadUrl', '')}"
            ))
        return "\n-----\n".join(docs)

class SearchPapersInput(BaseModel):
    """Input object to search papers with the CORE API."""
    query: str = Field(description="The query to search for on the selected archive.")
    max_papers: int = Field(description="The maximum number of papers to return. It's default to 1, but you can increase it up to 10 in case you need to perform a more comprehensive search.", default=1, ge=1, le=10)

class DecisionMakingOutput(BaseModel):
    """Output object of the decision making node."""
    requires_research: bool = Field(description="Whether the user query requires research or not.")
    answer: Optional[str] = Field(default=None, description="The answer to the user query. It should be None if the user query requires research, otherwise it should be a direct answer to the user query.")

class JudgeOutput(BaseModel):
    """Output object of the judge node."""
    is_good_answer: bool = Field(description="Whether the answer is good or not.")
    feedback: Optional[str] = Field(default=None, description="Detailed feedback about why the answer is not good. It should be None if the answer is good.")

def format_tools_description(tools: list[BaseTool]) -> str:
    return "\n\n".join([f"- {tool.name}: {tool.description}\n Input arguments: {tool.args}" for tool in tools])

async def print_stream(app: CompiledStateGraph, input: str) -> Optional[BaseMessage]:
    display(Markdown("## New research running"))
    display(Markdown(f"### Input:\n\n{input}\n\n"))
    display(Markdown("### Stream:\n\n"))

    # Stream the results
    all_messages = []
    async for chunk in app.astream({"messages": [input]}, stream_mode="updates"):
        for updates in chunk.values():
            if messages := updates.get("messages"):
                all_messages.extend(messages)
                for message in messages:
                    message.pretty_print()
                    print("\n\n")

    # Return the last message if any
    if not all_messages:
        return None
    return all_messages[-1]

# ------------------------------------------------------------------ Agent state (cell 23)
class AgentState(TypedDict):
    """The state of the agent during the paper research process."""
    requires_research: bool = False
    num_feedback_requests: int = 0
    is_good_answer: bool = False
    messages: Annotated[Sequence[BaseMessage], add_messages]

# ------------------------------------------------------------------ Agent tools (cell 25)
@tool("search-papers", args_schema=SearchPapersInput)
def search_papers(query: str, max_papers: int = 1) -> str:
    """Search for scientific papers using the CORE API.

    Example:
    {"query": "Attention is all you need", "max_papers": 1}

    Returns:
        A list of the relevant papers found with the corresponding relevant information.
    """
    try:
        return CoreAPIWrapper(top_k_results=max_papers).search(query)
    except Exception as e:
        return f"Error performing paper search: {e}"

@tool("download-paper")
def download_paper(url: str) -> str:
    """Download a specific scientific paper from a given URL.

    Example:
    {"url": "https://sample.pdf"}

    Returns:
        The paper content.
    """
    try:
        http = urllib3.PoolManager(
            cert_reqs='CERT_NONE',
        )

        # Mock browser headers to avoid 403 error
        headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36',
            'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8',
            'Accept-Language': 'en-US,en;q=0.5',
            'Accept-Encoding': 'gzip, deflate, br',
            'Connection': 'keep-alive',
        }
        max_retries = 5
        for attempt in range(max_retries):
            response = http.request('GET', url, headers=headers,
                                    timeout=urllib3.Timeout(connect=10, read=60))  # added timeout
            if 200 <= response.status < 300:
                pdf_file = io.BytesIO(response.data)
                with pdfplumber.open(pdf_file) as pdf:
                    text = ""
                    for page in pdf.pages:
                        text += (page.extract_text() or "") + "\n"  # fixed: None on image-only pages
                return text
            elif attempt < max_retries - 1:
                time.sleep(2 ** (attempt + 2))
            else:
                # fixed: urllib3 responses have .status and .data (not .status_code / .text)
                raise Exception(f"Got non 2xx when downloading paper: {response.status} {response.data[:200]}")
    except Exception as e:
        return f"Error downloading paper: {e}"

@tool("ask-human-feedback")
def ask_human_feedback(question: str) -> str:
    """Ask for human feedback. You should call this tool when encountering unexpected errors."""
    # Same as the notebook: the question appears in the terminal where uvicorn runs; type the answer there.
    try:
        return input(question)
    except (EOFError, OSError):
        return "No human feedback is available. Continue with the best available information."

tools = [search_papers, download_paper, ask_human_feedback]
tools_dict = {tool.name: tool for tool in tools}

# ------------------------------------------------------------------ Workflow nodes (cells 27 and 39)
# LLMs: Gemini configuration
base_llm = ChatGoogleGenerativeAI(
    model=MODEL_NAME,
    temperature=0.0,
    google_api_key=gemini_key
)

decision_making_llm = base_llm.with_structured_output(
    DecisionMakingOutput
)

agent_llm = base_llm.bind_tools(tools)

judge_llm = base_llm.with_structured_output(
    JudgeOutput
)

def _ends_with_user_turn(messages):
    """Added for Gemini: the last message sent to the model must come from the user.
    If the conversation ends with a plain AI message (plan or feedback), a short user
    message is appended to the request only. The stored state is not changed."""
    msgs = list(messages)
    if msgs and isinstance(msgs[-1], AIMessage) and not msgs[-1].tool_calls:
        msgs.append(HumanMessage(content="Continue."))
    return msgs

# Decision making node
def decision_making_node(state: AgentState):
    """Decide whether research is required."""
    system_prompt = SystemMessage(content=decision_making_prompt)
    response: DecisionMakingOutput = decision_making_llm.invoke(
        [system_prompt] + state["messages"]
    )

    output = {"requires_research": response.requires_research}

    if response.answer:
        output["messages"] = [AIMessage(content=response.answer)]

    return output


# Task router
def router(state: AgentState):
    if state["requires_research"]:
        return "planning"
    return "end"


# Planning node
def planning_node(state: AgentState):
    system_prompt = SystemMessage(
        content=planning_prompt.format(
            tools=format_tools_description(tools)
        )
    )
    response = base_llm.invoke(
        [system_prompt] + _ends_with_user_turn(state["messages"])
    )
    return {"messages": [response]}


# Tool call node (final version from notebook cell 39)
def tools_node(state: AgentState):
    """Execute tool calls and return ToolMessages."""
    outputs = []

    last_message = state["messages"][-1]
    tool_calls = getattr(last_message, "tool_calls", [])

    for tool_call in tool_calls:
        tool_name = tool_call["name"]
        tool_args = tool_call["args"]
        tool_id = tool_call["id"]

        if tool_name not in tools_dict:
            result = f"Error: Unknown tool '{tool_name}'"
        else:
            try:
                result = tools_dict[tool_name].invoke(tool_args)
            except Exception as e:
                result = f"Tool execution failed: {type(e).__name__}: {e}"

        outputs.append(
            ToolMessage(
                content=str(result),
                name=tool_name,
                tool_call_id=tool_id,
            )
        )

    return {"messages": outputs}


# Agent node
def agent_node(state: AgentState):
    """Call Gemini with the current conversation and tool results."""
    system_prompt = SystemMessage(content=agent_prompt)

    # Keep the existing message history, including tool-call messages.
    conversation = [system_prompt] + _ends_with_user_turn(state["messages"])

    response = agent_llm.invoke(conversation)

    return {"messages": [response]}


# Continue or finish tool execution
def should_continue(state: AgentState):
    last_message = state["messages"][-1]

    if last_message.tool_calls:
        return "continue"
    return "end"


# Judge node
def judge_node(state: AgentState):
    num_feedback_requests = state.get("num_feedback_requests", 0)

    if num_feedback_requests >= 2:
        return {"is_good_answer": True}

    system_prompt = SystemMessage(content=judge_prompt)
    response: JudgeOutput = judge_llm.invoke(
        [system_prompt] + _ends_with_user_turn(state["messages"])
    )

    output = {
        "is_good_answer": response.is_good_answer,
        "num_feedback_requests": num_feedback_requests + 1,
    }

    if response.feedback:
        output["messages"] = [
            AIMessage(content=response.feedback)
        ]

    return output


# Final answer router
def final_answer_router(state: AgentState):
    if state["is_good_answer"]:
        return "end"
    return "planning"

# ------------------------------------------------------------------ Workflow definition (cell 34)
# Initialize the StateGraph
workflow = StateGraph(AgentState)

# Add nodes to the graph
workflow.add_node("decision_making", decision_making_node)
workflow.add_node("planning", planning_node)
workflow.add_node("tools", tools_node)
workflow.add_node("agent", agent_node)
workflow.add_node("judge", judge_node)

# Set the entry point of the graph
workflow.set_entry_point("decision_making")

# Add edges between nodes
workflow.add_conditional_edges(
    "decision_making",
    router,
    {
        "planning": "planning",
        "end": END,
    }
)
workflow.add_edge("planning", "agent")
workflow.add_edge("tools", "agent")
workflow.add_conditional_edges(
    "agent",
    should_continue,
    {
        "continue": "tools",
        "end": "judge",
    },
)
workflow.add_conditional_edges(
    "judge",
    final_answer_router,
    {
        "planning": "planning",
        "end": END,
    }
)

# Compile the graph
app = workflow.compile()

# ------------------------------------------------------------------ Test inputs (cell 43)
test_inputs = [
    "Download and summarize the findings of this paper: https://pmc.ncbi.nlm.nih.gov/articles/PMC11379842/pdf/11671_2024_Article_4070.pdf",

    "Can you find 8 papers on quantum machine learning?",

    """Find recent papers (2023-2024) about CRISPR applications in treating genetic disorders,
    focusing on clinical trials and safety protocols""",

    """Find and analyze papers from 2023-2024 about the application of transformer architectures in protein folding prediction,
    specifically looking for novel architectural modifications with experimental validation."""
]

# ================================================================== Added for the website
def content_to_text(content):
    """Gemini can return content as a string or a list of parts; normalize to a string."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in content)
    return str(content)


async def stream_research(query: str):
    """Website version of print_stream: yields 'step' events while the graph runs, then 'final'."""
    final_text = None
    try:
        async for chunk in app.astream({"messages": [query]}, stream_mode="updates"):
            for node, updates in chunk.items():
                for message in (updates or {}).get("messages") or []:
                    text = content_to_text(message.content)
                    if isinstance(message, AIMessage) and not message.tool_calls and text.strip():
                        final_text = text
                    if isinstance(message, AIMessage) and message.tool_calls:
                        text = "Calling: " + ", ".join(f"{c['name']}({json.dumps(c['args'], default=str)[:120]})" for c in message.tool_calls)
                    yield {"type": "step", "node": node, "text": text[:400]}
    except GraphRecursionError:
        yield {"type": "step", "node": "system", "text": "Step limit reached. Returning the last answer produced."}
    yield {"type": "final", "text": final_text or "No answer was returned."}


# ---- System checks: the diagnostic cells of the notebook, as functions
def check_versions():
    """Notebook cells 7, 10, 11, 31, 36."""
    from importlib.metadata import version, PackageNotFoundError
    packages = ["langchain", "langchain-core", "langchain-community", "langgraph", "langgraph-checkpoint",
                "langchain-google-genai", "google-generativeai", "langsmith", "pdfplumber"]
    out = {"python": sys.version.split()[0], "model": MODEL_NAME}
    for p in packages:
        try:
            out[p] = version(p)
        except PackageNotFoundError:
            out[p] = "NOT INSTALLED"
    return out


def check_gemini():
    """Notebook cells 8 and 9."""
    llm = ChatGoogleGenerativeAI(model=MODEL_NAME, google_api_key=gemini_key, temperature=0)
    response = llm.invoke("Reply with exactly: Gemini is working")
    return {"reply": content_to_text(response.content)}


def check_core():
    """Notebook cell 16."""
    import requests
    response = requests.get(
        "https://api.core.ac.uk/v3/search/works",
        headers={"Authorization": f"Bearer {core_key}"},
        params={"q": "machine learning", "limit": 3},
        timeout=30,
    )
    out = {"status_code": response.status_code}
    if response.ok:
        out["titles"] = [p.get("title", "Title unavailable") for p in response.json().get("results", [])]
    else:
        out["error"] = response.text[:500]
    return out


def check_tool_calling():
    """Notebook cells 29 and 30."""
    q = "Search for 2 research papers about quantum machine learning."
    ai_message = agent_llm.invoke([HumanMessage(content=q)])
    out = {"tool_calls": ai_message.tool_calls}
    if not ai_message.tool_calls:
        out["note"] = "The model did not call a tool."
        return out
    tool_call = ai_message.tool_calls[0]
    tool_result = tools_dict[tool_call["name"]].invoke(tool_call["args"])
    out["tool_result_preview"] = str(tool_result)[:1000]
    tool_message = ToolMessage(content=str(tool_result), name=tool_call["name"], tool_call_id=tool_call["id"])
    final_message = agent_llm.invoke([HumanMessage(content=q), ai_message, tool_message])
    out["model_reply"] = content_to_text(final_message.content)
    out["further_tool_calls"] = final_message.tool_calls
    return out


def workflow_info():
    """Notebook cells 18, 28, 38, 40: graph, tools and prompts."""
    graph = app.get_graph()
    return {
        "nodes": list(graph.nodes.keys()),
        "mermaid": graph.draw_mermaid(),
        "tools": [{"name": t.name, "description": t.description} for t in tools],
        "prompts": {
            "decision_making_prompt": decision_making_prompt,
            "planning_prompt": planning_prompt,
            "agent_prompt": agent_prompt,
            "judge_prompt": judge_prompt,
        },
        "test_inputs": test_inputs,
    }


# ================================================================== Interactive sessions (pause for the user)
# The notebook graph above is unchanged. web_app is the same graph compiled with a memory checkpointer
# and a pause after the planning node, so the website can ask "do you want to change anything?".
import uuid
from langgraph.checkpoint.memory import MemorySaver

web_app = workflow.compile(checkpointer=MemorySaver(), interrupt_after=["planning"])
sessions = {}   # thread_id -> {"query", "final", "files"}


def _describe(node, upd):
    """Turn one node update into a readable event for the task bar and the main screen."""
    msgs = upd.get("messages") or []
    text = "\n\n".join(content_to_text(m.content) for m in msgs).strip()
    ev = {"type": "phase", "node": node, "title": node, "text": text[:500], "next": ""}
    if node == "decision_making":
        need = bool(upd.get("requires_research"))
        ev.update(title="Decision: this needs paper research" if need else "Decision: I can answer this directly",
                  text=text[:3000], next="Planning" if need else "Final answer")
    elif node == "planning":
        ev.update(title="Plan ready", text=text[:6000], next="Your review")
    elif node == "agent":
        calls = [c for m in msgs for c in (getattr(m, "tool_calls", None) or [])]
        if calls:
            ev.update(title="Calling tools", next="Tools",
                      text="\n".join(f"- `{c['name']}` {json.dumps(c['args'], default=str)[:300]}" for c in calls))
        else:
            ev.update(title="Answer drafted", text=text[:1500], next="Judge")
    elif node == "tools":
        ev.update(title="Tool results received", next="Agent",
                  text="\n\n".join(f"**{m.name}**: {content_to_text(m.content)[:600]}" for m in msgs))
    elif node == "judge":
        ok = bool(upd.get("is_good_answer"))
        ev.update(title="Judge: answer accepted" if ok else "Judge: revision requested", text=text[:2000],
                  next="Final answer" if ok else "Planning (revision)")
    return ev


async def _drive(thread_id, graph_input):
    s = sessions[thread_id]
    config = {"configurable": {"thread_id": thread_id}, "recursion_limit": 40}
    try:
        while True:
            rejected = False
            async for chunk in web_app.astream(graph_input, config, stream_mode="updates"):
                for node, upd in chunk.items():
                    if node.startswith("__"):
                        continue
                    upd = upd or {}
                    if node == "judge" and upd.get("is_good_answer") is False:
                        rejected = True
                    if node in ("agent", "decision_making"):
                        for m in upd.get("messages") or []:
                            t = content_to_text(m.content)
                            if isinstance(m, AIMessage) and not m.tool_calls and t.strip():
                                s["final"] = t
                    yield _describe(node, upd)
            if web_app.get_state(config).next and rejected:
                graph_input = None   # the judge asked for a revision: re-plan without bothering the user
                continue
            break
    except GraphRecursionError:
        yield {"type": "note", "text": "Step limit reached. Showing the last answer produced."}
        yield {"type": "final", "text": s.get("final") or "No answer was returned."}
        return
    snap = web_app.get_state(config)
    if snap.next:   # paused after planning: ask the user
        yield {"type": "checkpoint", "plan": content_to_text(snap.values["messages"][-1].content)}
    else:
        yield {"type": "final", "text": s.get("final") or "No answer was returned."}


def _cfg(thread_id):
    if thread_id not in sessions:
        raise KeyError("Unknown session. Please start a new search.")
    return {"configurable": {"thread_id": thread_id}}


async def start_session(query: str):
    thread_id = uuid.uuid4().hex[:12]
    sessions[thread_id] = {"query": query, "final": None, "files": []}
    yield {"type": "session", "id": thread_id}
    async for ev in _drive(thread_id, {"messages": [query]}):
        yield ev


async def resume_session(thread_id: str, action: str, text: str = ""):
    config = _cfg(thread_id)
    if action == "revise" and text.strip():
        # the change request is added to the conversation, then planning runs again
        web_app.update_state(config, {"messages": [HumanMessage(content=f"Change request from the user: {text.strip()}")]},
                             as_node="decision_making")
    async for ev in _drive(thread_id, None):
        yield ev


async def enhance_session(thread_id: str, text: str):
    config = _cfg(thread_id)
    web_app.update_state(
        config,
        {"messages": [HumanMessage(content=f"Please improve your previous answer. Request from the user: {text.strip()}")],
         "num_feedback_requests": 0, "is_good_answer": False, "requires_research": True},
        as_node="decision_making")
    async for ev in _drive(thread_id, None):
        yield ev

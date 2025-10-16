from typing import List, Literal, TypedDict
from langchain_core.output_parsers import StrOutputParser
from langchain_ollama import ChatOllama
from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, StateGraph
import os
from prompt import SummarizeResponse, REFINE_PROMPT, SUMMARIZE_PROMPT, PARSER_PROMPT, parser
from dotenv import load_dotenv

load_dotenv()

# Lấy thông tin model từ env hoặc để mặc định
llm_model = os.getenv("LLM_MODEL", "mistral-small3.1")
ollama_base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

# Kết nối Ollama
llm = ChatOllama(
    model=llm_model,
    # base_url=ollama_base_url
)

# Các chain
initial_summary_chain = SUMMARIZE_PROMPT | llm | StrOutputParser()
refine_summary_chain = REFINE_PROMPT | llm | StrOutputParser()
chain_parse = PARSER_PROMPT | llm | parser


class State(TypedDict):
    contents: List[str]
    index: int
    summary: str
    language: str
    output: SummarizeResponse


def generate_initial_summary(state: State, config: RunnableConfig):
    language = state["language"]
    summary = initial_summary_chain.invoke(
        {"context": state["contents"][0], "language": language},
        config,
    )
    return {"summary": summary, "index": 1}


def refine_summary(state: State, config: RunnableConfig):
    content = state["contents"][state["index"]]
    language = state["language"]

    summary = refine_summary_chain.invoke(
        {"existing_answer": state["summary"], "context": content, "language": language},
        config,
    )
    return {"summary": summary, "index": state["index"] + 1}


def should_refine(state: State) -> Literal["refine_summary", "parse_json"]:
    if state["index"] >= len(state["contents"]):
        return "parse_json"
    else:
        return "refine_summary"


def parse_json_output(state: State):
    summary = state["summary"]
    summary = chain_parse.invoke(
        {"summary": summary, "language": state["language"]},
    )
    return {"output": summary}


# Build graph
graph = StateGraph(State)
graph.add_node("generate_initial_summary", generate_initial_summary)
graph.add_node("refine_summary", refine_summary)
graph.add_node("parse_json", parse_json_output)

graph.add_edge(START, "generate_initial_summary")
graph.add_conditional_edges("generate_initial_summary", should_refine)
graph.add_conditional_edges("refine_summary", should_refine)
graph.add_edge("refine_summary", "parse_json")  # Final step
graph.set_finish_point("parse_json")

summary_meeting_agent = graph.compile(debug=True)

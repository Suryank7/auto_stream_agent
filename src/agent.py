import os
import json
from typing import Literal
from dotenv import load_dotenv

load_dotenv()

from langgraph.graph import StateGraph, END
from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage

from .state import AgentState
from .rag import setup_rag
from .tools import mock_lead_capture

# --- Configuration ---
KB_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), "knowledge_base.md")
retriever = setup_rag(KB_PATH)

# We use Hugging Face Inference API wrapped in ChatHuggingFace for message compatibility
from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint

repo_id = "HuggingFaceH4/zephyr-7b-beta"

endpoint = HuggingFaceEndpoint(
    repo_id=repo_id,
    task="text-generation",
    max_new_tokens=512,
    do_sample=False,
    temperature=0.1,
)

llm = ChatHuggingFace(llm=endpoint)

# --- Nodes ---

def router_node(state: AgentState):
    """
    Decides the next step based on intent or current state.
    """
    # If we are already in high_intent mode and not finished, stay there.
    cur_intent = state.get("intent")
    gathered = state.get("gathered_info", {})
    
    if cur_intent == "high_intent" and not gathered.get("complete"):
        return {"intent": "high_intent"} # Keep existing intent
        
    messages = state["messages"]
    last_msg = messages[-1].content
    
    system_prompt = """You are an intent classifier for AutoStream.
    Classify the user's message into exactly one of these categories:
    - greeting: Casual greetings like 'hi', 'hello'.
    - inquiry: Questions about pricing, plans, policies, or features.
    - high_intent: Explicit interest in buying, signing up, or choosing a plan.
    
    Output ONLY the category name. Do not explain.
    """
    
    # HF models can be chatty, so we enforce strict prompting
    response = llm.invoke([SystemMessage(content=system_prompt), HumanMessage(content=last_msg)])
    intent = response.content.strip().lower()
    
    # Clean up any extra text if the model generates more than just the word
    if "greeting" in intent: intent = "greeting"
    elif "inquiry" in intent: intent = "inquiry"
    elif "high_intent" in intent: intent = "high_intent"
    
    # Fallback normalization
    valid_intents = ["greeting", "inquiry", "high_intent"]
    if intent not in valid_intents:
        # Heuristic fallback
        if "card" in last_msg or "buy" in last_msg or "sign" in last_msg:
            intent = "high_intent"
        elif "?" in last_msg:
            intent = "inquiry"
        else:
            intent = "greeting"
            
    return {"intent": intent}

def greeting_node(state: AgentState):
    return {"messages": [AIMessage(content="Hello! Welcome to AutoStream. How can I assist you with our automated video editing tools today?")]}

def inquiry_node(state: AgentState):
    messages = state["messages"]
    query = messages[-1].content
    
    # RAG Retrieval
    docs = retriever.invoke(query)
    context_text = "\n\n".join([d.page_content for d in docs])
    
    rag_prompt = f"""You are a helpful support agent for AutoStream.
    Answer the user's question using ONLY the following context.
    If the answer is not in the context, politely say you don't know but can put them in touch with sales.
    
    Context:
    {context_text}
    
    User Question: {query}
    """
    
    response = llm.invoke(rag_prompt)
    return {"messages": [response]}

def lead_capture_node(state: AgentState):
    """
    Conversation loop to gather Name, Email, Platform.
    Uses function calling (tools) to detect if parameters are ready.
    """
    messages = state["messages"]
    
    # Define the tool schema for the LLM to use when it has all info
    tools = [mock_lead_capture]
    llm_with_tools = llm.bind_tools(tools)
    
    # We maintain a specific system prompt for this phase
    system_prompt = """You are a sales agent for AutoStream.
    Your goal is to finalize the signup by collecting the user's:
    1. Name
    2. Email
    3. Creator Platform (e.g., YouTube, Instagram)
    
    Review the conversation history.
    - If you are missing any of these 3 fields, ask for them politely. You can ask for 1 or 2 at a time.
    - If you have ALL 3 fields, IMMEDIATELY call the `mock_lead_capture` tool with the details. Do not ask more questions.
    """
    
    # Filter messages? Passing full history is usually fine.
    response = llm_with_tools.invoke([SystemMessage(content=system_prompt)] + messages)
    
    # If the LLM called the tool, we execute it and mark complete
    if response.tool_calls:
        tool_call = response.tool_calls[0]
        args = tool_call["args"]
        result_str = mock_lead_capture(**args)
        
        # Mark as complete in state
        return {
            "messages": [response, AIMessage(content=result_str)],
            "gathered_info": {"complete": True}
        }
    
    return {"messages": [response]}

# --- Graph Construction ---

def decide_next_node(state: AgentState) -> Literal["greeting", "inquiry", "lead_capture"]:
    return state["intent"]

workflow = StateGraph(AgentState)

workflow.add_node("router", router_node)
workflow.add_node("greeting", greeting_node)
workflow.add_node("inquiry", inquiry_node)
workflow.add_node("lead_capture", lead_capture_node)

workflow.set_entry_point("router")

workflow.add_conditional_edges(
    "router",
    decide_next_node,
    {
        "greeting": "greeting",
        "inquiry": "inquiry",
        "high_intent": "lead_capture"
    }
)

workflow.add_edge("greeting", END)
workflow.add_edge("inquiry", END)
workflow.add_edge("lead_capture", END) # The loop is handled by main loop calling the agent again

app = workflow.compile()

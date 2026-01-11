from typing import TypedDict, Annotated, List, Optional
from langgraph.graph.message import add_messages
from langchain_core.messages import BaseMessage

class AgentState(TypedDict):
    """
    State for the AutoStream agent.
    - messages: Conversation history
    - intent: Detected intent (greeting, inquiry, high_intent)
    - gathered_info: Dictionary to store detected user details
    """
    messages: Annotated[List[BaseMessage], add_messages]
    intent: Optional[str]
    gathered_info: dict

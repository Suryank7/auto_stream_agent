import os
import sys
from dotenv import load_dotenv

# Load environment variables (expecting OPENAI_API_KEY)
load_dotenv()

from langchain_core.messages import HumanMessage
from src.agent import app

def main():
    print("Initializing AutoStream Agent (Hugging Face Powered)...")
    if not os.environ.get("HUGGINGFACEHUB_API_TOKEN"):
        print("Error: HUGGINGFACEHUB_API_TOKEN is not set. Please set it in a .env file or environment.")
        return

    # Start conversation loop
    print("\nAgent: Hi! I'm the AutoStream assistant. How can I help you today? (Type 'quit' to exit)")
    
    # Initial state
    chat_history = []
    
    while True:
        try:
            user_input = input("\nYou: ")
            if user_input.lower() in ["quit", "exit"]:
                print("Goodbye!")
                break
            
            # Run the graph
            # We pass the full history or just the new message?
            # LangGraph 'messages' key usually appends. We can pass just the new message.
            inputs = {"messages": [HumanMessage(content=user_input)]}
            
            # Invoke the graph
            # We use stream or invoke. Invoke returns the final state.
            final_state = app.invoke(inputs)
            
            # The agent might add multiple messages (e.g. tool calls + response)
            # We want to print the LAST AIMessage that is content (not tool call)
            # OR we simply print whatever the agent returned that is new.
            
            # For simplicity, let's just print the last message content from the agent.
            messages = final_state["messages"]
            last_message = messages[-1]
            
            print(f"Agent: {last_message.content}")
            
        except Exception as e:
            print(f"An error occurred: {e}")

if __name__ == "__main__":
    main()

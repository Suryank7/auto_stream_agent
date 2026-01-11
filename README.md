# AutoStream Conversational Agent

A RAG-powered conversational AI agent for "AutoStream", a fictional SaaS company. Built with **LangGraph**, **LangChain**, **Hugging Face Inference API**, and **Local Embeddings**.

> [!NOTE]
> **Why Hugging Face?**
> The assignment suggested OpenAI or Gemini, but due to **API Quota Limits (RateLimitError: 429)** and **Regional Availability** issues with those providers during development, this project was built using **Hugging Face's Inference API** (using `HuggingFaceH4/zephyr-7b-beta`) and **Local Embeddings** (`sentence-transformers`). This ensures the project runs completely free and without immediate quota blockers for evaluation.

## 🚀 How to Run Locally

1.  **Clone the Repository** (or unzip the project folder).
2.  **Install Dependencies**:
    ```bash
    pip install -r requirements.txt
    ```
3.  **Set Up Environment Variables**:
    Create a `.env` file in the root directory and add your Hugging Face API Token:
    ```env
    HUGGINGFACEHUB_API_TOKEN=your_token_here
    ```
4.  **Run the Agent**:
    ```bash
    python main.py
    ```

## 🧪 Demo Questions
Try these inputs to test different capabilities:

1.  **Greeting**
    -   "Hi"
    -   "Hello, who are you?"

2.  **RAG (Knowledge Base)**
    -   "What is the pricing for the Pro plan?"
    -   "Do you offer refunds?"
    -   "Does the Basic plan have AI captions?"

3.  **Lead Capture (High Intent)**
    -   "I want to sign up for the Pro plan."
    -   "This sounds great, I'm ready to buy."

4.  **Full Flow Example**
    -   *User*: "Tell me about your pricing."
    -   *Agent*: (Responds with Basic/Pro details)
    -   *User*: "I want the Pro plan."
    -   *Agent*: "Great! What is your name?"
    -   *User*: "John Doe"
    -   *Agent*: "Thanks John, what is your email?"
    -   *User*: "john@example.com"
    -   *Agent*: "And which platform are you on?"
    -   *User*: "YouTube"
    -   *Agent*: "Lead captured successfully: John Doe, john@example.com, YouTube"

## 🏗️ Architecture Explanation

### Why LangGraph?
I chose **LangGraph** over basic LangChain chains because it provides a **stateful, cyclic graph** architecture. This is crucial for:
-   **Conversation Persistence**: Maintaining state (`AgentState`) across multiple turns.
-   **Cyclic Workflow**: Allowing the agent to loop back to the user to ask missing questions during lead capture (Human-in-the-loop pattern).
-   **Explicit Control Flow**: Clearly defining transitions between `Intent Detection`, `RAG`, and `Lead Capture` modes.

### State Management
State is managed using a `TypedDict` class (`AgentState`) containing:
-   `messages`: The full history of `BaseMessage` objects to retain context.
-   `intent`: The current classification of the user's intent.
-   `gathered_info`: A dictionary to persist captured lead details (Name, Email, Platform) until the tool is called.

## 📱 WhatsApp Integration Strategy

To integrate this agent with WhatsApp using Webhooks (e.g., via Twilio or Meta Cloud API):

1.  **Webhook Endpoint**: Create a FastAPI/Flask endpoint (e.g., `/webhook`) to receive POST requests from WhatsApp.
2.  **Session Management**: Since WhatsApp is stateless, use a Redis or database layer to map the `From` phone number to a persistent `thread_id` in LangGraph.
    -   *Logic*: `thread_id = hash(user_phone_number)`
3.  **Processing**:
    -   On incoming message: specific `config={"configurable": {"thread_id": thread_id}}` is passed to `app.invoke()`.
    -   LangGraph's "checkpointer" (e.g., `MemorySaver` or `PostgresSaver`) retrieves the previous state for that user.
4.  **Response**: The agent's text response is sent back to the WhatsApp API to deliver the message to the user.

## 📂 Project Structure
-   `src/agent.py`: Core graph definition and nodes.
-   `src/rag.py`: Knowledge base loading and retrieval logic.
-   `main.py`: CLI entry point.
-   `knowledge_base.md`: Source data for RAG.

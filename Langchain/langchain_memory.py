"""
LLMs are completely stateless—they have zero memory of previous messages unless you explicitly send the entire conversation history back to the API on every single turn.
This code solves two fundamental problems in conversational AI: giving a stateless LLM "memory" (Part 1) and preventing that memory from blowing up your token limit and API bill (Part 2).
"""

from dotenv import load_dotenv
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv(override=True)

# 1. Store histories per session
store = {}
def get_session_history(session_id: str):
    if session_id not in store:
        store[session_id] = InMemoryChatMessageHistory()
    return store[session_id]

# 2. Initialize Gemini
llm = ChatGoogleGenerativeAI(model="gemini-3.8-flash")

# 3. Build prompt & chain
prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant."),
    MessagesPlaceholder(variable_name="history"),
    ("human", "{input}"),
])

chain = prompt | llm

# 4. Wrap with message history
chain_with_history = RunnableWithMessageHistory(
    chain,
    get_session_history,
    input_messages_key="input",
    history_messages_key="history",
)

# Usage
config = {"configurable": {"session_id": "user_123"}}
print(chain_with_history.invoke({"input": "Hi, I'm Alex!"}, config=config).content)
print(chain_with_history.invoke({"input": "What is my name?"}, config=config).content)


from langchain_core.messages import trim_messages
from langchain_core.runnables import RunnablePassthrough

trimmer = trim_messages(
    max_tokens=500,
    strategy="last",
    token_counter=llm,        # Uses Gemini's token counter (or use `len` for message-window trimming)
    include_system=True,
    start_on="human",
)

# Pipe the trimmer before the prompt, then wrap with RunnableWithMessageHistory
trimmed_chain = (
    RunnablePassthrough.assign(history=lambda x: trimmer.invoke(x["history"]))
    | prompt
    | llm
)

chain_with_trimmed_history = RunnableWithMessageHistory(
    trimmed_chain,
    get_session_history,
    input_messages_key="input",
    history_messages_key="history",
)

"""

Part 1: Giving the LLM Memory

• store = {} & get_session_history: Because multiple users talk to your app at once, you need a dictionary mapping each session_id (e.g., "user_123") to their own isolated list of past messages (InMemoryChatMessageHistory).
• MessagesPlaceholder(variable_name="history"): Think of this as an empty dynamic slot inside your prompt template. Before sending the prompt to Gemini, LangChain automatically injects all previous HumanMessage and AIMessage objects right into this slot.
• RunnableWithMessageHistory: This is an automatic wrapper around your chain. Every time you call .invoke() with {"session_id": "user_123"}, it does three things behind the scenes:
	1. Fetches past messages for "user_123" using get_session_history.
	2. Injects them into the history placeholder and sends the whole bundle to Gemini.
	3. Saves both your new input and Gemini's new reply back into store["user_123"] for next time.

    

Part 2: Preventing Context Overflow (trim_messages)

If Alex chats for 2 hours, store["user_123"] grows to 50,000 tokens. Sending 50,000 tokens on every message becomes slow, expensive, and eventually crashes when it hits the model's context limit.
• trim_messages(...): Acts like a sliding window scissors tool.
	• max_tokens=500 & strategy="last": Keeps only the most recent messages that fit within 500 tokens, dropping the oldest ones.
	• include_system=True: Never deletes the "You are a helpful assistant." system instruction at the top.
	• start_on="human": Ensures the trimmed conversation always starts cleanly with a user question rather than a random half-cut AI reply.
• RunnablePassthrough.assign(history=...): Intercepts the full history list right before it enters the prompt, runs the trimmer over it, and passes only the shortened version to Gemini.

"""
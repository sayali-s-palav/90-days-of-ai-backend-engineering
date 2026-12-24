# we did not create chunks for this data because the data is too small

from langchain_community.document_loaders import CSVLoader
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_community.vectorstores import DocArrayInMemorySearch
from langchain_classic.chains import RetrievalQA

from dotenv import load_dotenv
from itertools import islice
load_dotenv()

loader = CSVLoader(file_path = "titanic_data.csv")
docs = list(islice(loader.lazy_load(), 100))
print(len(docs))

# 2. Embed and store in vector DB
embeddings = GoogleGenerativeAIEmbeddings(model="gemini-embedding-001")
# vector = embeddings.embed_query("Hello, world!")
# print(len(vector))
# print(vector[:5])   # combined this overall creates numerical repesentation for this piece of text

db = DocArrayInMemorySearch.from_documents(docs, embeddings)

# query = "Find female passengers who boarded at Southampton"
# resp = db.similarity_search(query)                # can be done in this way as well
# # print(f"Resp : {list(resp)}")
# print(len(resp))

# 3. Set up retriever and Gemini LLM
# so to ans our questions from the doc we use "retrieval" like below code : 
retriever = db.as_retriever()
llm = ChatGoogleGenerativeAI(temperature = 0.9, model = "gemini-3.8-flash")

# 4. Build RetrievalQA chain with verbose=True for debugging
qa_stuff = RetrievalQA.from_chain_type(         # Interface for fetching documents
    llm = llm,
    chain_type = "stuff",
    retriever = retriever,
    verbose = True
)

query = "Find female passengers who boarded at Southampton in first class"
response = qa_stuff.invoke(query)["result"]

print("response : ",response)


"""

similarity_search() vs. RetrievalQA + LLM

Think of your vector database (db) as a librarian, and the LLM (Gemini) as a research assistant.

1. What db.similarity_search(query) does (Raw Search Only)

• How it works: It converts your query into numbers (vectors) and finds the top 4 rows in titanic_data.csv whose text looks mathematically closest to your words.
• What it returns: Raw, unedited rows from your CSV (e.g., PassengerId: 2, Survived: 1, Pclass: 1, Name: Cumings, Mrs. John Bradley...).
• The problem: It does not read, filter, or understand the data. Even if you ask for "first class", similarity_search might accidentally return a 3rd-class passenger from Southampton just because the words "female" and "Southampton" matched strongly.

2. What RetrievalQA + LLM does (Search + Thinking)

RetrievalQA connects two steps together (this is called RAG — Retrieval-Augmented Generation):
1. Retrieval (retriever = db.as_retriever()): Behind the scenes, the retriever actually runs similarity_search() for you! It fetches the relevant rows from db.
2. Generation (llm): It hands those fetched rows + your question to Gemini and says: "Read these 4 rows and write a clear answer to the user's question."


Why we use retriever instead of calling db.similarity_search() manually

as_retriever() wraps your vector database in a standard LangChain interface so it can plug directly into chains like RetrievalQA (and lets you easily configure settings like search_kwargs={"k": 10} to fetch 10 rows instead of 4).

"""


##########################################      Interview questions :    ########################################

"""

This single script covers the entire core RAG (Retrieval-Augmented Generation) pipeline. Interviewers love asking questions based on a mini-project like this because it tests whether you actually understand how RAG works under the hood—and where it breaks.
Here are the top interview questions you can expect from this exact code, along with the strong answers you should know.

1. RAG Architecture & Core Concepts

• Q: Walk me through how your RAG pipeline works step-by-step.
	• What to say: 1) Load: CSVLoader turns each CSV row into a LangChain Document. 2) Embed & Store: GoogleGenerativeAIEmbeddings converts text into dense numerical vectors, and DocArrayInMemorySearch stores them in RAM. 3) Retrieve: When a user asks a question, the retriever embeds the query and uses cosine similarity to fetch the top-k matching rows. 4) Generate: The Stuff chain injects those rows into a prompt and passes them to Gemini (ChatGoogleGenerativeAI) to generate a grounded answer.
• Q: Why did you skip chunking (TextSplitter) here, and when would you need it?
	• What to say: Each CSV row is already short and self-contained (representing one passenger), so splitting isn't needed. You must chunk long documents (like PDFs or articles) so they fit inside the LLM's context window and so embeddings stay focused on a single topic rather than diluting the meaning of a 50-page document into one vector.

2. Embeddings & Vector Databases

• Q: What is the difference between embed_query() and embed_documents()?
	• What to say: Both convert text to vectors, but models like gemini-embedding-001 optimize them differently under the hood (asymmetric embeddings)—embed_documents() optimizes passages for storage/indexing, while embed_query() optimizes short search questions to match against those passages.
• Q: Why did you use DocArrayInMemorySearch, and what are its limitations in production?
	• What to say: It is great for rapid prototyping because it runs in-memory with zero setup. In production, you wouldn't use it because data is lost when the script stops (no persistence) and it doesn't scale to millions of vectors—you would switch to a persistent vector DB like Chroma, Qdrant, Pinecone, or pgvector.

3. Retrieval & Chains (RetrievalQA)

• Q: What does chain_type="stuff" mean, and what are the alternatives?
	• What to say: "stuff" literally "stuffs" all retrieved documents into a single prompt. It is fast and makes only one LLM call, but it fails if the retrieved documents exceed the LLM's context limit. Alternatives are:
		• map_reduce: Summarizes each document separately, then combines the summaries (handles huge data, but slow/expensive due to many LLM calls).
		• refine: Updates an answer iteratively document-by-document.
• Q: What is the difference between db.similarity_search() and RetrievalQA?
	• What to say: similarity_search() only performs semantic vector matching and returns raw documents. RetrievalQA pairs a retriever with an LLM so the model can actually read, reason over, filter, and summarize those retrieved documents into a natural language answer.
• Q: Why is RetrievalQA in langchain-classic now, and what replaced it?
	• What to say: RetrievalQA is a legacy chain that hides prompt templates and makes streaming or chat history hard to customize. Modern LangChain replaced it with LCEL (LangChain Expression Language) or create_retrieval_chain + create_stuff_documents_chain.

4. Practical Pitfalls & Tuning (Senior-Level Follow-ups)

• Q: Your query asks "How many women survived..."—why might this RAG pipeline give the wrong answer?
	• What to say: Vector search is bad at math and global aggregations. By default, as_retriever() only fetches the top k=4 rows. The LLM never sees the other 96 rows, so it will undercount. For counting/filtering tabular CSV data accurately, you should use a SQL Agent / Pandas DataFrame Agent instead of vector RAG.
• Q: Why would temperature=0.9 be risky in a RAG system?
	• What to say: High temperature (0.9) increases creativity and randomness, which increases the risk of hallucinations. For factual Q&A over documents, you should set temperature=0 so the LLM sticks strictly to the retrieved context.
• Q: Why did you use islice(loader.lazy_load(), 100) instead of loader.load()[:100]?
	• What to say: lazy_load() returns a Python generator that streams rows one by one. Wrapping it in islice stops reading the file at row 100, saving memory on huge CSV files instead of loading the entire file into RAM first.
Would you like to:
Practice a mock interview where I ask you follow-up scenarios one by one?Refactor this script into modern LCEL syntax (which interviewers often ask candidates to write on a whiteboard)?


"""
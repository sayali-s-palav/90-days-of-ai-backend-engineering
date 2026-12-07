from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableBranch
from dotenv import load_dotenv
import seaborn as sns

load_dotenv()

df = sns.load_dataset('titanic').head(100)
df.to_csv('titanic_data.csv', index=False)

town = "Southampton"
filtered_df = df[(df['embark_town'] == town) & (df['sex'] == 'female')]
summary_data = filtered_df['survived'].value_counts().to_dict() # e.g., {1: 140, 0: 63}


llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite", temperature=0)

# 1. Define two specialized destination chains
stats_prompt = ChatPromptTemplate.from_template(
    "You are a strict data analyst. Using ONLY this filtered data for women from Southampton "
    "(1 = survived, 0 = died): {data}\n"
    "Answer the question with exact numbers: {query}"
)
history_prompt = ChatPromptTemplate.from_template(
    "You are a Titanic historian. Explain the historical context behind: {query}"
)

stats_chain = stats_prompt | llm | StrOutputParser()
history_chain = history_prompt | llm | StrOutputParser()

# 2. Define a router prompt to classify the user's question
router_prompt = ChatPromptTemplate.from_template(
    "Classify this question as either 'STATS' or 'HISTORY'. Respond with one word only.\n"
    "Question: {query}"
)
router_chain = router_prompt | llm | StrOutputParser()

# 3. Combine into a Multi-Prompt Branching Chai
full_chain = {
    "topic": router_chain,
    "query": lambda x: x["query"],
    "data": lambda x: x.get("data", "No data provided")
} | RunnableBranch(
    (lambda x: "STATS" in x["topic"].upper(), stats_chain),
    history_chain  # Default fallback if not STATS
)

# Test it:
print(full_chain.invoke({"query": "How many women survived in Southampton?", "data": summary_data}))
print(full_chain.invoke({"query": "Why did first class passengers get lifeboats first?"}))

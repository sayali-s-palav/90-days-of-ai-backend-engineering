import os
from dotenv import load_dotenv
import seaborn as sns

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

df = sns.load_dataset('titanic').head(100)
df.to_csv('titanic_data.csv', index=False)

town = "Southampton"
filtered_df = df[(df['embark_town'] == town) & (df['sex'] == 'female')]
summary_data = filtered_df['survived'].value_counts().to_dict() # e.g., {1: 140, 0: 63}


# print(f"head : {df.head()}")

# LLM chain : 
llm = ChatGoogleGenerativeAI(temperature = 0.9, model = "gemini-3.8-flash")

prompt = ChatPromptTemplate.from_template(
    "Based on this survival count data (1 = survived, 0 = died): {data}\n"
    "Answer the question: How many women survived from the town {town}?"
)

chain = prompt | llm | StrOutputParser()

response = chain.invoke({"town" : town, "data": summary_data})
print(f"Resp : {response}")

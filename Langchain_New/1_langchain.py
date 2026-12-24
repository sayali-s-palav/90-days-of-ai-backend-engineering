from langchain.chat_models import init_chat_model
from dotenv import load_dotenv

load_dotenv()

model = init_chat_model(
    model="gemini-2.5-flash", 
    model_provider="google_genai",
)

resp = model.invoke("What is the capital of Moon ?")

# print(resp.content)
print(resp.text)

# print(resp.response_metadata)
# print(resp.usage_metadata)


"""     
(Best for LCEL chains)
When building chains, pipe the model into StrOutputParser() to automatically flatten content blocks into a single Python str:

from langchain_core.output_parsers import StrOutputParser

chain = model | StrOutputParser()
print(chain.invoke("What is the capital of Moon ?"))

"""
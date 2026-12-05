# Input will be a customer review and we will generate a json structure from it

customer_review = """\
This leaf blower is pretty amazing.  It has four settings:\
candle blower, gentle breeze, windy city, and tornado. \
It arrived in two days, just in time for my wife's \
anniversary present. \
I think my wife liked it so much she was speechless. \
So far I've been the only one using it, and I've been \
using it every other morning to clear the leaves on our lawn. \
It's slightly more expensive than the other leaf blowers \
out there, but I think it's worth it for the extra features.
"""

review_template = """\
For the following text, extract the following information:

gift: Was the item purchased as a gift for someone else? \
Answer True if yes, False if not or unknown.

delivery_days: How many days did it take for the product \
to arrive? If this information is not found, output -1.

price_value: Extract any sentences about the value or price,\
and output them as a comma separated Python list.

Format the output as JSON with the following keys:
gift
delivery_days
price_value

text: {text}
"""

from pathlib import Path
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import JsonOutputParser

load_dotenv(override=True)

def parse_customer_review(review_text: str, model: str = "gemini-3.5-flash-lite") -> dict:
    # 1. Initialize the Gemini model with temperature=0 for consistent extraction
    llm = ChatGoogleGenerativeAI(model=model, temperature=0)

    # 2. Build the prompt template
    prompt = ChatPromptTemplate.from_template(review_template)

    # 3. Initialize the JSON output parser
    parser = JsonOutputParser()

    # 4. Chain them together: Prompt -> Model -> JSON Parser
    chain = prompt | llm | parser

    # 5. Run the chain and return a Python dictionary
    return chain.invoke({"text": review_text})


if __name__ == "__main__":
    parsed_data = parse_customer_review(customer_review)

    print("Output type:", type(parsed_data))
    print("Full dictionary:", parsed_data)
    print("Is it a gift?:", parsed_data["gift"])
    print("Delivery days:", parsed_data["delivery_days"])
    print("Price/value notes:", parsed_data["price_value"])

"""
• temperature=0 (Determinism vs. Creativity): Setting temperature to 0 forces the LLM to pick the highest-probability next token, making outputs consistent and repeatable. You use 0 for data extraction/JSON parsing, and 0.7–1.0 for creative writing or brainstorming.

• LCEL (LangChain Expression Language - the | pipe operator): The syntax prompt | llm | parser creates a RunnableSequence. It standardizes how data flows between components and automatically gives your chain built-in .invoke(), .batch(), and .stream() methods without extra code.

• Structured Outputs & Parsing (JsonOutputParser vs. Pydantic): Simply asking an LLM in text to "Format the output as JSON" is fragile—LLMs sometimes wrap JSON in markdown backticks (```json ... ```) or hallucinate extra text, breaking json.loads(). Output parsers inject formatting instructions into the prompt and strip out extra text to return a clean Python dictionary.
"""
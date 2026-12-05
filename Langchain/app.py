# Both generate_recipe and get_completion functions through langchain

import os
from pathlib import Path
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

# Load GOOGLE_API_KEY from your .env file
load_dotenv()
# load_dotenv(Path(__file__).with_name(".env"), override=True)

def get_completion(prompt, model="gemini-3.5-flash-lite", temperature=0):
    llm = ChatGoogleGenerativeAI(
        model=model,
        temperature=temperature,
    )
    # .invoke() accepts a plain string directly and returns an AIMessage object
    response = llm.invoke(prompt)
    return response.content

# 2. Structured recipe function using LangChain's prompt template & LCEL pipe (|)
def generate_recipe(ingredients, cuisine, diet, model="gemini-3.5-flash-lite"):
    llm = ChatGoogleGenerativeAI(model=model, temperature=0.7)
    
    prompt_template = ChatPromptTemplate.from_template(
        """Generate one food recipe using these ingredients: {ingredients}
            Recipe should not be more than 100 words.
            Cuisine: {cuisine}
            Diet: {diet}
        """
    )
    
    # Chain the prompt -> model -> string parser together
    chain = prompt_template | llm | StrOutputParser()
    
    return chain.invoke({
        "ingredients": ingredients,
        "cuisine": cuisine,
        "diet": diet
    })

if __name__ == "__main__":
    print("--- Testing get_completion ---")
    print(get_completion("What is 1+1?"))

    print("\n--- Testing generate_recipe ---")
    recipe = generate_recipe(
        ingredients="paneer, tomatoes, spinach, garlic",
        cuisine="Indian",
        diet="Vegetarian"
    )
    print(recipe)

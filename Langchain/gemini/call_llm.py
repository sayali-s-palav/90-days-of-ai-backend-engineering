# This is using direct API calls to gemini ie without using langchain

from dotenv import load_dotenv
from google import genai

load_dotenv()

client = genai.Client()

def generate_recipe(ingredients, cuisine, diet):
    prompt = f'''
    Generate one food recipe using these ingredients: {ingredients}
    Recipe should not be more than 100 words
    Cuisine: {cuisine}
    Diet: {diet}
    '''
    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=prompt
    )
    return response.text


if __name__ == "__main__":
    recipe = generate_recipe(
        ingredients="paneer, tomatoes, spinach, garlic",
        cuisine="Indian",
        diet="Vegetarian"
    )
    print(recipe)
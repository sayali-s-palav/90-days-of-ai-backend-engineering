# Calling OpenAI functions through google because OpenAI key is not free

import os
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

# Initialize the client pointing to Google's OpenAI-compatible endpoint
client = OpenAI(
    api_key=os.getenv("GOOGLE_API_KEY"),
    base_url=os.getenv("BASE_URL")
)

def get_completion(prompt, model="gemini-3.5-flash-lite"):
    messages = [{"role": "user", "content": prompt}]
    response = client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=0, 
    )
    # Note: .content is now accessed with a dot, not ["content"]
    return response.choices[0].message.content

if __name__ == "__main__":
    print("Using URL:", repr(os.getenv("BASE_URL")))
    response = get_completion("What is 1+1?")
    print(response)


"""
The main difference is the SDK (library) each function uses: generate_recipe uses Google's native google-genai SDK, while get_completion uses the openai compatibility SDK.
Both functions call Gemini models under the hood, but they use completely different Python libraries, client setups, and response formats.

Key Takeaways : 

• Native vs. Portable: generate_recipe uses Google's official SDK (google-genai), which gives you direct access to Gemini-exclusive features (like Google Search grounding, native audio/video inputs, and context caching) without needing a base_url. get_completion uses the OpenAI standard, making it easy to swap between Gemini, OpenAI, Groq, or Ollama later.
• Specific vs. Reusable: generate_recipe hardcodes a prompt template around ingredients, cuisine, and diet, whereas get_completion is a general-purpose building block you can call inside other functions (you could actually call get_completion(prompt) inside generate_recipe!).
• Syntax Detail: In get_completion, make sure the return line includes the list index `` (response.choices.message.content), because `choices` is a list of possible replies.
Which SDK do you want to stick with for your project—Google's native google-genai SDK (simpler setup for Gemini) or the OpenAI SDK (portable across different AI providers)?

"""
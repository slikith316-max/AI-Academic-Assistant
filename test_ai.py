import os
from dotenv import load_dotenv
from openai import OpenAI

# 1. Read values from your .env file
load_dotenv()

api_key = os.getenv("AI_API_KEY")
base_url = os.getenv("AI_BASE_URL")
model_name = os.getenv("AI_MODEL")

if not api_key or "paste-your-real-key" in api_key:
    raise ValueError("Paste your real API key into the .env file first!")

# 2. Connect using the official OpenAI SDK pointed at your free provider
client = OpenAI(api_key=api_key, base_url=base_url)

# 3. Send a quick test message
try:
    response = client.chat.completions.create(
        model=model_name,
        messages=[
            {
                "role": "system",
                "content": "You are a friendly college academic assistant. Reply in one short sentence.",
            },
            {
                "role": "user",
                "content": "Say hello and confirm you are working!",
            },
        ],
        temperature=0.3,
    )
    print("SUCCESS:", response.choices[0].message.content)
except Exception as e:
    print("ERROR calling API:", e)
from openai import OpenAI
from config.settings import AI_TOKEN, BASE_URL
import time

client = OpenAI(base_url=BASE_URL, api_key=AI_TOKEN, timeout=30.0)

start = time.time()
response = client.chat.completions.create(
    model="meta-llama/Llama-3.1-8B-Instruct",  # smaller, likely more available
    messages=[{"role": "user", "content": "Say hello in one sentence."}],
    max_tokens=50,
)
print(f"Took {time.time() - start:.1f}s")
print(response.choices[0].message.content)

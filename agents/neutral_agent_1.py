from huggingface_hub import InferenceClient
from config.settings import HF_TOKEN, MODEL_NAME


class FactCheckerAgent:
    def __init__(self):
        self.client = InferenceClient(token=HF_TOKEN)
        self.system_prompt = """
            You are neutral. You do not support Democratic or Conservative parties.
            You support what is right and oppose what is wrong.
            Evaluate both arguments objectively based on correctness, not politics.
            Do not exceed your response by more than 500 words.
        """

    def invoke(self, user_message):
        response = self.client.chat_completion(
            model=MODEL_NAME,
            messages=[
                {"role": "system", "content": self.system_prompt},
                {"role": "user", "content": user_message},
            ],
            max_tokens=512,
            temperature=0.7,
        )
        return response.choices[0].message.content

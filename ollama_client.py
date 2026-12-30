import asyncio

import httpx

from config import Settings


class OllamaClient:
    def __init__(self, client: httpx.AsyncClient, settings: Settings):
        self.client = client
        self.settings = settings

    async def chat(self, messages: list[dict[str, str]]) -> str:
        # Ollama is stateless: prepend the system instruction on every call.
        # Do not mutate the conversation history or store the prompt in Redis.
        system_prompt = self.settings.ollama_system_prompt.strip()
        if system_prompt:
            messages = [{'role': 'system', 'content': system_prompt}, *messages]
        # Use an overall deadline as well as HTTP client's per-operation timeout.
        async with asyncio.timeout(self.settings.ollama_timeout):
            response = await self.client.post(
                '/api/chat',
                json={
                    'model': self.settings.ollama_model,
                    'messages': messages,
                    'stream': False,
                    'keep_alive': self.settings.ollama_keep_alive,
                    'options': {
                        'num_ctx': self.settings.ollama_num_ctx,
                        'num_predict': self.settings.ollama_num_predict,
                        'temperature': self.settings.ollama_temperature,
                    },
                    'think': False,
                },
            )
            response.raise_for_status()
            answer = response.json()['message']['content']
            if not isinstance(answer, str) or not answer.strip():
                raise ValueError('Ollama returned an empty or invalid response')
            return answer

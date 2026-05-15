import httpx

from app.agent.prompts import SYSTEM_PROMPT
from app.config import settings


class OpenAICompatibleLLMClient:
    def __init__(self):
        provider = settings.llm_provider.lower()
        api_key = settings.llm_api_key
        if provider == "dashscope":
            api_key = api_key or settings.dashscope_api_key
            default_base_url = "https://dashscope.aliyuncs.com/compatible-mode/v1"
            missing_key_message = "LLM_API_KEY or DASHSCOPE_API_KEY is required for DashScope qwen-max Agent answers"
        else:
            default_base_url = "https://api.openai.com/v1"
            missing_key_message = "LLM_API_KEY is required for /v3 Agent answers"
        if not api_key:
            raise ValueError(missing_key_message)
        self.api_key = api_key
        self.base_url = (settings.llm_base_url or default_base_url).rstrip("/")
        self.model = settings.llm_model

    async def stream_answer(self, user_prompt: str):
        url = f"{self.base_url}/chat/completions"
        headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            "stream": True,
            "temperature": 0.2,
        }
        async with httpx.AsyncClient(timeout=settings.agent_timeout_seconds) as client:
            async with client.stream("POST", url, headers=headers, json=payload) as response:
                response.raise_for_status()
                async for line in response.aiter_lines():
                    if not line.startswith("data: "):
                        continue
                    data = line.removeprefix("data: ").strip()
                    if data == "[DONE]":
                        break
                    # Keep parsing lightweight; OpenAI-compatible chunks place text under delta.content.
                    import json

                    chunk = json.loads(data)
                    content = chunk["choices"][0].get("delta", {}).get("content")
                    if content:
                        yield content

import base64
import importlib
import json
from typing import Any, List, Optional

import requests
from langchain.chat_models.base import BaseChatModel

try:
    from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
    from langchain_core.outputs import ChatGeneration, ChatResult

except ImportError:
    schema_messages = importlib.import_module("langchain.schema")
    AIMessage = schema_messages.AIMessage
    HumanMessage = schema_messages.HumanMessage
    SystemMessage = schema_messages.SystemMessage
    ChatGeneration = schema_messages.ChatGeneration
    ChatResult = schema_messages.ChatResult
from pydantic import BaseModel


class Metadata(BaseModel):
    context_window: int = 4096


class DeltaresOllamaLLM(BaseChatModel):
    """A LangChain wrapper around your own HTTP‐serving chat model."""

    base_url: str  # e.g. "https://api.mycompany.ai"
    model_name: str  # e.g. "my‐finetuned‐gpt"
    metadata: Metadata = Metadata()
    headers: Optional[dict] = None  # e.g. {"Authorization": "Bearer ..."}

    def _generate(
        self,
        messages: List[SystemMessage | HumanMessage | AIMessage],
        stop: Optional[List[str]] = None,
        **kwargs: Any,
    ) -> ChatResult:
        # Build a simple prompt by concatenating roles+contents (LangChain integration)
        prompt_parts: List[str] = []
        for m in messages:
            prompt_parts.append(f"{m.type.upper()}: {m.content}\n")
        payload = {
            "model": self.model_name,
            "prompt": "".join(prompt_parts),
            "stream": False,
            "options": {
                "temperature": kwargs.get("temperature", 0.2),
                "max_tokens": kwargs.get("max_tokens", 512),
            },
        }

        resp = requests.post(f"{self.base_url}/api/generate", json=payload, headers=self.headers, verify=False)
        resp.raise_for_status()
        try:
            data = resp.json()
        except ValueError:
            data = {"response": resp.text}

        generations: List[ChatGeneration] = []
        content = data.get("response") or data.get("text") or ""
        generations.append(ChatGeneration(message=AIMessage(content=content)))
        return ChatResult(generations=generations)

    def chat_completion(self, messages: List[dict], temperature: float = 0.2, max_tokens: int = 512) -> dict:
        """Convenience method for direct chat-style calls.

        messages: list of dicts, each dict may contain keys: 'role', 'content', and optional 'images' (list of base64 strings).
        Returns a dict with at least the `content` key containing the model response text.
        """
        payload = {
            "model": self.model_name,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": False,
        }

        resp = requests.post(f"{self.base_url}/api/generate", json=payload, headers=self.headers, verify=False)
        resp.raise_for_status()
        try:
            data = resp.json()
        except ValueError:
            # fallback to raw text
            return {"content": resp.text}

        # Common response fields: 'response', 'text', or 'choices'
        if isinstance(data, dict):
            if "response" in data:
                return {"content": data["response"]}
            if "text" in data:
                return {"content": data["text"]}
            if "choices" in data and data["choices"]:
                # handle OpenAI-like shape
                first = data["choices"][0]
                return {"content": first.get("text") or first.get("message", {}).get("content")}

        return {"content": str(data)}

    @property
    def _identifying_params(self) -> dict:
        return {"model_name": self.model_name, "base_url": self.base_url}

    @property
    def llm_type(self) -> str:
        return "custom_chat"

    @property
    def _identifying_params(self) -> dict:
        return {"model_name": self.model_name}

    @property
    def _llm_type(self) -> str:
        # this is the string by which LangChain will label/log your model
        return "ollama"

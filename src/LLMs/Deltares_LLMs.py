from langchain.llms.base import LLM
from typing import List, Optional, Any
from pydantic import BaseModel


class Metadata(BaseModel):
    context_window: int = 4096


class DeltaresOllamaLLM(LLM):
    client: Any = None
    model_name: str = None
    metadata: Metadata = Metadata()

    def set_up(self, model_name: str, host: str):
        # Setup client
        self.client = None  # Replace with LangChain-specific client setup if needed
        self.model_name = model_name

    def _call(self, prompt: str, stop: Optional[List[str]] = None) -> str:
        # Send request to the ollama API
        response = self.client.chat(model=self.model_name, messages=[{
            "role": "system",
            "content": "You are a Q&A assistant. Your goal is to answer questions as accurately as possible based on the instructions and context provided."
        }, {
            "role": "user",
            "content": prompt
        }])
        

        # Ensure the response is a string
        if isinstance(response, dict) and 'content' in response:
            return response['content']
        else:
            return str(response)  # Fallback to converting to string

    def chat(self, messages: List, **kwargs) -> str:
        # Convert list of messages to a single string
        messages_to_list_of_dicts = [dict(message) for message in messages]
        response = self.client.chat(model=self.model_name, messages=messages_to_list_of_dicts)
        if 'message' in response:
            return response['message']['content']
        else:
            raise ValueError(f"Unexpected response format: {response}")

    @property
    def _identifying_params(self):
        return {"model_name": self.model_name}

    @property
    def llm_type(self) -> str:
        return "ollama"

    @property
    def _llm_type(self) -> str:
        return "ollama"

    class Config:
        arbitrary_types_allowed = True




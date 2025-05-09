import pytest
from src.LLMs.Deltares_LLMs import DeltaresOllamaLLM, Metadata

MODELS = [
    "gemma3:27b",
    "gemma3:latest",
    "llama3.1:70b",
    "llama3.1:latest",
    "llama3.2-vision:latest",
    "llama3.3:latest",
    "llama3:70b",
    "qwen2.5:32b",
    "qwen2.5-coder:32b",
    "qwen3:30b-a3b-q8_0",
    "qwen3:32b",
    "qwen3:latest",
    "qwq:latest",
    "starcoder2:3b",
]
host = "https://chat-api.directory.intra"

class TestDeltaresOllamaLLM:

    @pytest.fixture
    def llm_instance(self):
        return DeltaresOllamaLLM()

    def test_set_up(self, llm_instance):
        model_name = MODELS[0]  # Use the first model for testing
        llm_instance.set_up(model_name, host)

        assert llm_instance.model_name == model_name
        assert llm_instance.client is None  # Replace with actual client setup check if implemented
    
    def test_call(self, llm_instance):
        model_name = MODELS[0]
        llm_instance.set_up(model_name, host)
        prompt = "What is the capital of France?"
        response = llm_instance._call(prompt)
        assert isinstance(response.message.content, str)
        assert "Paris" in response.message.content  # Check if the response contains the expected answer
        assert len(response.message.content) > 0


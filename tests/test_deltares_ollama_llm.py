import os

import pytest
try:
    from langchain.messages import (
            HumanMessage,
            SystemMessage
    )
except ImportError:
    # For older versions of langchain, these were in langchain_core.schema
    from langchain.schema import (
        HumanMessage,
        SystemMessage,
    )

from ms5_ragss.LLMs.Deltares_LLMs import DeltaresOllamaLLM, ModelMetadata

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


@pytest.mark.skipif(
    "GITHUB_ACTIONS" in os.environ,
    reason="Skip test on GitHub Actions, you can run it locally.",
)
class TestDeltaresOllamaLLM:
    def test_call(self):
        model_name = MODELS[0]
        llm_instance = DeltaresOllamaLLM(
            base_url=host,
            model_name=model_name,
            model_metadata=ModelMetadata(context_window=4096),
        )
        # 2. Prepare your chat history
        messages = []
        messages.append(
            [
                SystemMessage(content="You are a helpful assistant."),
                HumanMessage(content="What is the capital of France?"),
            ]
        )

        # 3. Generate a response
        result = llm_instance.generate(messages)

        # 4. Extract and print the assistant’s reply
        assert "paris" in result.generations[0][0].text.lower()

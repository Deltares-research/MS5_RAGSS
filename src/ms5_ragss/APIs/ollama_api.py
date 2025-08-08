import json

import requests
from langchain_ollama import OllamaLLM


class OllamaAPI():
    """
    OllamaAPI provides methods to interact with the Ollama API through a reverse proxy.
    This class allows users to check the server status, list available models, and send
    messages to a specified model endpoint.

    Parameters
    ----------
    url : str, optional
        The base URL of the Ollama API reverse proxy. Default is "https://chat-api.directory.intra".
    model : str, optional
        The default model to use for generating responses. Default is "qwen3:latest".
    """

    def __init__(
        self,
        url: str = "https://chat-api.directory.intra",
        model: str = "qwen3:latest",
        temperature: float = 0.2,
        max_tokens: int = 512,
    ):
        """
        Initializes the OllamaAPI with the specified URL and model.

        Parameters
        ----------
        url : str, optional
            The base URL of the Ollama API reverse proxy. Default is "https://chat-api.directory.intra".
        model : str, optional
            The default model to use for generating responses. Default is "llama3.3:latest".
        temperature : float, optional
            The temperature setting for the model's responses. Default is 0.2.
        """
        self.url = url
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens

    def check_server_status(self):
        """
        Checks if the server at the specified URL is up and running.

        Sends a HEAD request to the server URL and determines its status based on the HTTP response code.

        Returns
        -------
        bool
            True if the server responds with status code 200, indicating it is up.
            False if the server responds with any other status code or if a request exception occurs.

        Notes
        -----
        SSL certificate verification is disabled (`verify=False`) for the request.
        Prints the server status or error message to the console.
        """
        try:
            response = requests.head(self.url, verify=False)
            if response.status_code == 200:
                print("Server is up!")
                return True
            else:
                print("Server is down!")
                return False
        except requests.RequestException as e:
            print(f"Error checking server status: {e}")
            return False

    def list_available_models(self):
        """
        Retrieves a list of available model names from the API.

        Sends a GET request to the API endpoint to fetch available models and returns
        their names as a list. If the request fails or an exception occurs, returns None.

        Returns
        -------
        list of str or None
            A list containing the names of available models if the request is successful,
            otherwise None.

        Raises
        ------
        None
            All exceptions are handled internally and will not be propagated.
        """
        try:
            response = requests.get(f"{self.url}/api/tags", verify=False)
            if response.status_code == 200:
                return [
                    model["name"] for model in json.loads((response.text))["models"]
                ]
            else:
                print(f"Failed to list models: {response.status_code}")
                return None
        except requests.RequestException as e:
            print(f"Error listing models: {e}")
            return None

    def send_message(self, prompt="Hello, how are you?"):
        """
        Send a test message to the model and retrieve its response.

        Parameters
        ----------
        prompt : str, optional
            The message to send to the model. Default is "Hello, how are you?".

        Returns
        -------
        dict or None
            The response from the model as a dictionary if the request is successful,
            otherwise None.

        Raises
        ------
        requests.RequestException
            If there is an error while sending the request.

        Notes
        -----
        This method sends a POST request to the model's `/api/generate` endpoint.
        SSL verification is disabled (`verify=False`).
        """
        try:
            data = {
                "model": self.model,
                "prompt": prompt,
                "stream": False,
                "temperature": self.temperature,
                "max_tokens": self.max_tokens,
            }
            response = requests.post(
                f"{self.url}/api/generate", json=data, verify=False
            )
            if response.status_code == 200:
                return json.loads((response.text))
            else:
                print(f"Failed to send test message: {response.status_code}")
                return None
        except requests.RequestException as e:
            print(f"Error sending test message: {e}")
            return None


# if __name__ == "__main__":
#     ollama_api = OllamaAPI()
#     print(ollama_api.list_available_models())

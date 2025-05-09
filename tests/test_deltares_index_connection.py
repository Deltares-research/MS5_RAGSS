import pytest
from unittest.mock import patch
from src.APIs.deltares_index_connection import DeltaresIndexConnection


class TestDeltaresIndexConnection:

    def test_init(self):
        with open("api_key.txt", "r") as f:
            api_key = f.read().strip()
        endpoint = "https://delta.search.windows.net"
        index_name = "kennisbank-vector"        
        deltares_connection = DeltaresIndexConnection(endpoint, index_name, api_key)

        assert deltares_connection.client is not None

    def test_search_documents(self, mocker):
        mocker.patch("azure.search.documents.SearchClient.search", return_value=[{"id": "1", "content": "test content"}])
        with open("api_key.txt", "r") as f:
            api_key = f.read().strip()
        endpoint = "https://delta.search.windows.net"
        index_name = "kennisbank-vector"        
        deltares_connection = DeltaresIndexConnection(endpoint, index_name, api_key)

        results = deltares_connection.search_documents("test query")
        assert len(results) == 1
        assert results[0]["id"] == "1"
        assert results[0]["content"] == "test content"
        assert deltares_connection.client is not None
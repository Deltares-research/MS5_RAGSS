from unittest.mock import patch

import pytest

from ms5_ragss.APIs.deltares_index_connection import DeltaresIndexConnection


class TestDeltaresIndexConnection:

    def test_init(self):
        with open("api_key.txt", "r") as f:
            api_key = f.read().strip()
        endpoint = "https://delta.search.windows.net"
        index_name = "kennisbank-vector"
        deltares_connection = DeltaresIndexConnection(endpoint, index_name, api_key)

        assert deltares_connection.client is not None

    def test_search_documents(self, mocker):
        # Mocking the SearchClient and its search method
        mock_search_client = mocker.patch(
            "ms5_ragss.APIs.deltares_index_connection.SearchClient"
        )
        mock_search_instance = mock_search_client.return_value
        mock_search_instance.search.return_value = [
            {"id": "1", "content": "Document 1"},
            {"id": "2", "content": "Document 2"},
        ]

        with open("api_key.txt", "r") as f:
            api_key = f.read().strip()
        endpoint = "https://delta.search.windows.net"
        index_name = "kennisbank-vector"
        deltares_connection = DeltaresIndexConnection(endpoint, index_name, api_key)

        results = deltares_connection.search_documents("SOS analysis")

        assert isinstance(results, list)
        assert len(results) == 2
        assert results[0]["id"] == "1"
        assert results[1]["id"] == "2"

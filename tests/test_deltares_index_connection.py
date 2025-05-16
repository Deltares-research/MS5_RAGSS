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
        with open("api_key.txt", "r") as f:
            api_key = f.read().strip()
        endpoint = "https://delta.search.windows.net"
        index_name = "kennisbank-vector"
        deltares_connection = DeltaresIndexConnection(endpoint, index_name, api_key)

        # Mock the search method
        mock_response = {
            "value": [
                {
                    "@search.score": 1.0,
                    "content": "This is a test document.",
                    "metadata": {"id": 1},
                }
            ]
        }
        mocker.patch.object(
            deltares_connection.client, "search", return_value=mock_response
        )

        query = "test"
        results = deltares_connection.search_documents(query)

        assert len(results) == 1

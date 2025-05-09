from azure.core.credentials import AzureKeyCredential
from azure.search.documents import SearchClient

class DeltaresIndexConnection:
    def __init__(self, endpoint: str, index_name: str, api_key: str):
        self.client = SearchClient(
            endpoint=endpoint,
            index_name=index_name,
            credential=AzureKeyCredential(api_key)
        )

    def search_documents(self, query: str):
        results = self.client.search(search_text=query, include_total_count=True, top=2)
        return [result for result in results]
import faiss
from langchain_community.docstore.in_memory import InMemoryDocstore
from langchain_community.vectorstores import FAISS


class FAISSVectorStore(FAISS):
    """
    A class that extends the FAISS vector store from LangChain to provide a custom
    implementation.

    This class initializes the FAISS vector store with only the embeddings model and
    takes care of the index and docstore initialization if not provided.

    It provides additional functionality for managing the vector store.
    """

    def __init__(
        self, embeddings, index: faiss.Index = None, docstore: InMemoryDocstore = None
    ):
        """
        Initializes the FAISS vector store with the embeddings model.

        Parameters
        ----------
        embeddings : Embeddings
            The embeddings model to use for vectorization.
        index : faiss.Index, optional
            The FAISS index to use. If not provided, a new IndexFlatL2 will be created.
        docstore : InMemoryDocstore, optional
            The document store to use. If not provided, an InMemoryDocstore will be created.
        """
        if docstore is None:
            docstore = InMemoryDocstore()
        if index is None:
            index = faiss.IndexFlatL2(len(embeddings.embed_query("test")))

        # Initialize the FAISS parent class with the embeddings, index, and docstore
        super().__init__(
            embeddings, index=index, docstore=docstore, index_to_docstore_id={}
        )

    def custom_method(self):
        """
        A custom method for the FAISSVectorStore class.
        This is just a placeholder for any custom functionality you might want to add.
        """
        pass

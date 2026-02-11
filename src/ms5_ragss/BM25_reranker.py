import math
from collections import Counter


class BM25:
    """BM25 re-ranker for a small corpus.   
    Args:
        corpus (list[str]): Sequence of documents (each document is a
            raw string). Documents are tokenized using :meth:`tokenize`.
        k1 (float): Term frequency saturation parameter (default 1.5).
        b (float): Length normalization parameter (default 0.75).   
    Attributes:
        corpus (list[list[str]]): Tokenized documents.
        k1 (float), b (float): BM25 hyperparameters.
        N (int): Number of documents.
        doc_lens (list[int]): Length (in tokens) of each document.
        avgdl (float): Average document length.
        doc_freqs (list[Counter]): Term frequencies per document.
        df (Counter): Document frequency per term.
        idf (dict): Precomputed IDF values per term.
    """ 
    def __init__(self, corpus, k1=1.5, b=0.75):
        """Index the provided corpus and precompute IDF values. 
        The constructor tokenizes each document and computes the
        collection statistics required by the BM25 scoring formula.
        """
        self.corpus = [self.tokenize(doc) for doc in corpus]
        self.k1 = k1
        self.b = b
        self.N = len(corpus)    
        self.doc_lens = [len(doc) for doc in self.corpus]
        self.avgdl = sum(self.doc_lens) / self.N if self.N > 0 else 0.0 
        self.doc_freqs = []
        self.df = Counter()
        self.idf = {}   
        for doc in self.corpus:
            freqs = Counter(doc)
            self.doc_freqs.append(freqs)
            for term in freqs:
                self.df[term] += 1  
        for term, freq in self.df.items():
            # IDF with BM25-style smoothing
            self.idf[term] = math.log((self.N - freq + 0.5) / (freq + 0.5) + 1) 
    
    def tokenize(self, text):
        """Tokenize a text string into a list of lowercased tokens. 
        This is a simple whitespace tokenizer that lowercases input.
        It returns an empty list for empty or non-string input. 
        Args:
            text (str): Input document string.  
        Returns:
            list[str]: Sequence of tokens.
        """
        if not isinstance(text, str):
            return []
        return text.lower().split() 
    
    def score(self, query_tokens, doc_index):
        """Compute the BM25 score for a single document.    
        Args:
            query_tokens (list[str]): Tokenized query terms.
            doc_index (int): Index of the document in the indexed corpus.   
        Returns:
            float: BM25 score for the document and query.
        """
        score = 0.0
        doc_freqs = self.doc_freqs[doc_index]
        doc_len = self.doc_lens[doc_index]  
        for term in query_tokens:
            if term not in doc_freqs:
                continue    
            tf = doc_freqs[term]
            idf = self.idf.get(term, 0.0)   
            denom = tf + self.k1 * (1 - self.b + self.b * doc_len / self.avgdl)
            score += idf * (tf * (self.k1 + 1)) / denom 
        return score    
    
    def rank(self, query_tokens):
        """Rank all documents for the provided query tokens.    
        The method returns a list of `(doc_index, score)` tuples sorted
        in descending order by score.   
        Args:
            query_tokens (list[str]): Tokenized query terms.    
        Returns:
            list[tuple[int, float]]: Sorted document indices and scores.
        """
        return sorted(
            [(i, self.score(query_tokens, i)) for i in range(self.N)],
            key=lambda x: x[1],
            reverse=True,
        )

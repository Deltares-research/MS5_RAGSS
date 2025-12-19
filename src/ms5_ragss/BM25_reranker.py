import math
from collections import Counter



class BM25:
    def __init__(self, corpus, k1=1.5, b=0.75):
        """
        corpus: list of documents, each document is a list of tokens
        """
        self.corpus = [self.tokenize(doc) for doc in corpus]
        self.k1 = k1
        self.b = b
        self.N = len(corpus)

        self.doc_lens = [len(doc) for doc in self.corpus]
        self.avgdl = sum(self.doc_lens) / self.N

        self.doc_freqs = []
        self.df = Counter()
        self.idf = {}

        for doc in self.corpus:
            freqs = Counter(doc)
            self.doc_freqs.append(freqs)
            for term in freqs:
                self.df[term] += 1
        # The IDF formula can be precalculated here without the query term
        for term, freq in self.df.items():
            self.idf[term] = math.log(
                (self.N - freq + 0.5) / (freq + 0.5) + 1
            )
    
    def tokenize(self, text):
        """
        Simple whitespace tokenizer and lowercasing.
        In general, there are complex tokenization methods, but for BM25 this suffices.
    
        """
        return text.lower().split()

    def score(self, query_tokens, doc_index):
        score = 0.0
        doc_freqs = self.doc_freqs[doc_index]
        doc_len = self.doc_lens[doc_index]

        for term in query_tokens:
            if term not in doc_freqs:
                continue

            tf = doc_freqs[term]
            idf = self.idf.get(term, 0.0)

            denom = tf + self.k1 * (
                1 - self.b + self.b * doc_len / self.avgdl
            )

            score += idf * (tf * (self.k1 + 1)) / denom

        return score

    def rank(self, query_tokens):
        return sorted(
            [(i, self.score(query_tokens, i)) for i in range(self.N)],
            key=lambda x: x[1],
            reverse=True
        )

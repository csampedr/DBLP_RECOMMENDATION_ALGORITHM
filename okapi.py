import math
import operator
from collections import defaultdict


class Okapi:
    """
    Implements the Okapi BM25 scoring function for document retrieval.
    """

    def __init__(self, indexer, k=1.2, b=0.75):
        """
        Initializes the BM25 model parameters and retrieves global index statistics.

        Args:
            indexer: An object containing the pre-calculated index data.
            k (float): BM25 parameter (controls term frequency saturation).
            b (float): BM25 parameter (controls document length normalization).
        """
        self.indexer = indexer
        self.k = k
        self.b = b
        self.avgdl = indexer.index.get('avgdl', 1.0)  # Use .get() for safety
        self.N = len(indexer.index.get('corpus', {}))  # Total number of documents

    def query(self, q_str, top_n=5):
        """
        Calculates BM25 scores for a query string against the indexed documents.

        Args:
            q_str (str): The search query string.
            top_n (int): The requested maximum number of results to display/return.

        Returns:
            list: A list of (article_id, score) tuples for ranked documents.
        """
        # Use defaultdict to simplify score accumulation (default score is 0.0)
        scores = defaultdict(float)

        # Preprocess the query (assuming it returns a list of terms)
        q_terms = self.indexer.text_preprocessing([q_str])

        for t in q_terms:
            postings = self.indexer.index['postings_lists'].get(t)
            if not postings:
                continue

            # Document Frequency (df) is the length of the postings list
            df = len(postings)

            # BM25 Inverse Document Frequency (IDF)
            idf = math.log2(((self.N - df + 0.5) / (df + 0.5)) + 1)

            for did, tf in postings:
                # Document Length (dl)
                # Safely get document length, falling back to 1.0 if not found
                doc_data = self.indexer.index['corpus'].get(did, {})
                dl = len(doc_data.get('text', [])) or 1.0  # Ensure dl is not zero

                # BM25 Score calculation (s)
                numerator = (self.k + 1) * tf
                denominator = self.k * (1 - self.b + self.b * dl / self.avgdl) + tf
                s = idf * (numerator / denominator)

                # Accumulate score directly using defaultdict
                scores[did] += s

        # Handle case where no terms match or no documents are scored
        if not scores:
            print("No relevant documents found for the given query.")
            return []

        # Sort results by score in descending order
        ranked_results = sorted(scores.items(), key=operator.itemgetter(1), reverse=True)

        # Display and return based on the user's specific top_n requirements
        return self.display_results(ranked_results, top_n=top_n)

    def display_results(self, results, top_n=5):
        """
        Displays search results based on top_n, but has special logic for
        returning results when top_n is non-positive:
        1. Displayed results: Max 5 if top_n <= 0.
        2. Returned results: All records if top_n <= 0.

        Args:
            results (list): A list of (did, score) tuples from the search.
            top_n (int): The requested maximum number of results.

        Returns:
            list: A list of (article_id, score) tuples mapped to external IDs.
        """

        # The DISPLAY limit: Use top_n if positive, otherwise default to 5.
        effective_display_n = top_n if top_n > 0 else 5
        # Cap the limit by the actual number of results available.
        display_limit = min(effective_display_n, len(results))

        # The RETURN limit: Use top_n if positive, otherwise return ALL results.
        effective_return_n = top_n if top_n > 0 else len(results)
        return_limit = min(effective_return_n, len(results))

        index = self.indexer.index
        ranked_documents = []

        for did, score in results[:return_limit]:
            # Safely retrieve the external Article ID (did2fn), falling back to the internal did.
            article_id = index.get('did2fn', {}).get(did, did)

            # Ensure the Article ID is an integer if it was the raw did (for consistency).
            if article_id == did and isinstance(did, str):
                try:
                    article_id = int(did)
                except ValueError:
                    pass

            ranked_documents.append((article_id, score))

        print(f"Displaying top {effective_display_n} documents")

        for did, score in results[:display_limit]:

            article_id = index.get('did2fn', {}).get(did, did)  # For display consistency
            doc_data = index.get('corpus', {}).get(did, {})
            title = index.get('title', {}).get(did)

            print(f'\nDocID: {did}')
            print(f'Score: {score:.4f}')

            if title:
                print(f'Title: {title}')

            url = doc_data.get('url')
            if url:
                print(f'URL: {url}')

            if article_id != did:
                print(f'Article ID: {article_id}')

        return ranked_documents

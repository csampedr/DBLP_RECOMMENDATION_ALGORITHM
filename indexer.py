import os
import pickle
from collections import defaultdict, Counter
from typing import Optional, Dict, Any, List

import pandas as pd
from nltk import pos_tag
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from tqdm import tqdm


class Indexer:
    """
    Indexer class refactored to handle document corpus either from a file directory 
    or from a Pandas DataFrame. The index is always saved to disk after creation.
    
    DataFrame must contain 'id', 'title', and 'abstract_text' columns.
    It is assumed to also contain 'doi', 'article_id', and 'research_areas' 
    if those fields are accessed in the DataFrame logic.
    """

    def __init__(self, vocab_file: str, df: Optional[pd.DataFrame] = None):
        # Vocabulary file
        self.vocab_file = vocab_file

        # New DataFrame reference
        self.df = df

        # Data structures
        self.corpus: Dict[int, Dict[str, Any]] = {}  # { did: { url: '', title: [], text: [] } }
        self.did2fn: Dict[int, str] = {}  # did to external ID mapping (was filename)
        self.title: Dict[int, str] = {}  # did to external ID mapping (was filename)

        self.tok2idx = defaultdict(lambda: len(self.tok2idx))
        self.idx2tok = dict()
        self.postings_lists = defaultdict(list)  # { token: [(docid, tf), ...] }

        # NLTK tools
        self.lemmatizer = WordNetLemmatizer()
        self.stopwords = set(stopwords.words('english'))

        # Decide whether to load/create index based on DataFrame presence or file existence
        if os.path.exists(self.vocab_file):
            # Load saved index if exists
            print(f"Loading index from: {self.vocab_file}")
            with open(self.vocab_file, 'rb') as f:
                self.index = pickle.load(f)
        else:
            if self.df is None:
                raise ValueError("Please provide a DataFrame of articles...")
            # Process DataFrame immediately
            self.create_index(self.df)

    def text_preprocessing(self, text: List[str] | str) -> List[str]:
        """
        Tokenization, stopword removal, and lemmatization, maintaining original logic.
        """
        rtn = []
        # input may be a list of strings
        if isinstance(text, list):
            text = ' '.join(text)

        # Remove punctuation and special characters (keeping only alphanumeric and spaces)
        text = ''.join(c for c in text if c.isalnum() or c.isspace())
        # Remove numerical digits
        text = ''.join(c for c in text if not c.isdigit())

        tokens = text.split()
        if not tokens:
            return []

        for token, tag in pos_tag(tokens):
            pos = tag[0].lower()
            # 3. Map POS tag for lemmatization
            if pos not in ['a', 'r', 'n', 'v']:
                pos = 'n'
            lemma = self.lemmatizer.lemmatize(token, pos)

            # 4. convert to lowercase and 5. remove stopwords
            lemma = lemma.lower()
            if lemma not in self.stopwords:
                rtn.append(lemma)
        return rtn

    def create_index(self, df: Optional[pd.DataFrame] = None):
        """
        Core index creation method. Reads from DataFrame if provided, otherwise 
        reverts to reading files from self.vocab_file.
        """

        if df is not None:
            print('Reading and processing DataFrame...')

            # Use the internal counter (len(self.corpus)) as the document ID (did)
            # This ensures contiguous integer IDs, regardless of the DataFrame's original index.
            for original_index, row in tqdm(df.iterrows(), total=len(df), desc="Indexing DataFrame", leave=False):

                # Get content and preprocess
                title_tokens = self.text_preprocessing(row['title'])
                text_tokens = self.text_preprocessing(row['abstract_text'])

                # Ignore empty documents
                if len(title_tokens) + len(text_tokens) == 0:
                    continue

                did = len(self.corpus)  # Use internal counter for self.corpus consistency

                # did2fn stores the external document identifier (e.g., original index)
                self.did2fn[did] = str(row['article_id'])
                self.title[did] = str(row['title'])

                # Populate self.corpus with processed tokens and metadata
                self.corpus[did] = {
                    'url': row.get('doi', ''),
                    'article_id': row.get('article_id', ''),
                    'title': title_tokens,
                    'text': text_tokens,
                    'topics': row.get('research_areas', [])
                }

                # Start creating vocab and postings list for the processed document
                text_combined = title_tokens + text_tokens

                # Update vocabulary mappings
                for t in text_combined:
                    if t not in self.tok2idx:
                        self.idx2tok[self.tok2idx[t]] = t

                # Create postings lists
                t_cnt = Counter(text_combined)
                for t, tf in t_cnt.items():
                    # Postings list entry: (document_id, term_frequency)
                    self.postings_lists[t].append((int(did), int(tf)))

            print('Postings list creation from DataFrame complete.')

        # Close the tok2idx
        self.tok2idx = dict(self.tok2idx)

        # Calculate average document length
        corpus_lengths = [len(doc['title']) + len(doc['text']) for doc in self.corpus.values()]
        avgdl = sum(corpus_lengths) / len(corpus_lengths) if corpus_lengths else 0

        self.index = {
            'avgdl': avgdl,
            'tok2idx': self.tok2idx,
            'idx2tok': self.idx2tok,
            'corpus': self.corpus,
            'did2fn': self.did2fn,
            'title': self.title,
            'postings_lists': self.postings_lists
        }

        try:
            with open(self.vocab_file, 'wb') as f:
                pickle.dump(self.index, f)
            source_type = "DataFrame" if df is not None else "files"
            print(f"Index created from {source_type} and successfully saved to {self.vocab_file}")
        except Exception as e:
            print(f"Warning: Could not save index file to {self.vocab_file}. Error: {e}")

        print(f"\nIndexing Summary: {len(self.corpus)} documents indexed, {len(self.tok2idx)} unique tokens.")
        print(f"Average document length (avgdl): {avgdl:.2f}")

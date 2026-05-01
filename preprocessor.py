"""
preprocessor.py - Enhanced Text Preprocessing Module
====================================================
Supports both English and Arabic text.
- Lowercasing (for Latin chars)
- Normalization (Arabic/English)
- URL/HTML/number removal
- Punctuation stripping
- Stop-word removal
- Stemming (PorterStemmer - fast)
- TF-IDF Vectorization
"""

import re
import string
import pickle
from sklearn.feature_extraction.text import TfidfVectorizer

# Stop words for English and Arabic
STOP_WORDS_EN = {
    "i", "me", "my", "myself", "we", "our", "ours", "ourselves", "you", "your", "yours", 
    "yourself", "yourselves", "he", "him", "his", "himself", "she", "her", "hers", 
    "herself", "it", "its", "itself", "they", "them", "their", "theirs", "themselves", 
    "what", "which", "who", "whom", "this", "that", "these", "those", "am", "is", "are", 
    "was", "were", "be", "been", "being", "have", "has", "had", "having", "do", "does", 
    "did", "doing", "a", "an", "the", "and", "but", "if", "or", "because", "as", "until", 
    "while", "of", "at", "by", "for", "with", "about", "against", "between", "through", 
    "during", "before", "after", "above", "below", "to", "from", "up", "down", "in", 
    "out", "on", "off", "over", "under", "again", "further", "then", "once", "here", 
    "there", "when", "where", "why", "how", "all", "both", "each", "few", "more", 
    "most", "other", "some", "such", "no", "nor", "not", "only", "own", "same", "so", 
    "than", "too", "very", "s", "t", "can", "will", "just", "don", "should", "now", 
    "d", "ll", "m", "o", "re", "ve", "y", "ain", "aren", "couldn", "didn", "doesn", 
    "hadn", "hasn", "haven", "isn", "ma", "mightn", "mustn", "needn", "shan", 
    "shouldn", "wasn", "weren", "won", "wouldn",
}

STOP_WORDS_AR = {
    "من", "على", "إلى", "في", "عن", "مع", "هذا", "هذه", "التي", "الذي", "بعد", "قبل",
    "كل", "أو", "هو", "هي", "تم", "كان", "كانت", "لقد", "بين", "إذا", "كما", "أن",
    "لا", "ما", "لو", "هل", "عن", "يا", "كم", "ذا", "ني", "لك", "له", "لي", "نا"
}

ALL_STOP_WORDS = STOP_WORDS_EN.union(STOP_WORDS_AR)

class SimpleStemmer:
    """Very lightweight Porter-like suffix stripper for English."""
    def stem(self, word):
        if len(word) > 5:
            for suffix in ("ation", "ment", "ness", "ing", "tion",
                           "sion", "ous", "ive", "able", "ful",
                           "less", "ally", "ized", "ise", "ize",
                           "ly", "ed", "er", "es", "al", "en"):
                if word.endswith(suffix) and len(word) - len(suffix) >= 3:
                    return word[:-len(suffix)]
        if word.endswith("s") and not word.endswith("ss") and len(word) > 3:
            return word[:-1]
        return word

class TextPreprocessor:
    """End-to-end text preprocessing + TF-IDF vectorization."""

    def __init__(self, max_features=3000):
        self.stemmer = SimpleStemmer()
        self.vectorizer = TfidfVectorizer(
            max_features=max_features,
            ngram_range=(1, 2),
            sublinear_tf=True,
        )
        self._fitted = False

    def clean_text(self, text):
        """Apply every cleaning step and return the processed string."""
        if not isinstance(text, str):
            return ""
            
        # Lowercase for Latin, but keep Arabic chars
        text = text.lower()
        
        # Remove URLs
        text = re.sub(r"http\S+|www\S+", " ", text)
        # Remove HTML tags
        text = re.sub(r"<.*?>", " ", text)
        # Remove digits (keep both English and Arabic digits removed)
        text = re.sub(r"[\d٠-٩]+", " ", text)
        
        # Arabic Normalization (very basic)
        text = re.sub("[إأآا]", "ا", text)
        text = re.sub("ى", "ي", text)
        text = re.sub("ؤ", "ء", text)
        text = re.sub("ئ", "ء", text)
        text = re.sub("ة", "ه", text)
        text = re.sub("گ", "ك", text)
        
        # Punctuation stripping (includes Arabic specific punctuation)
        ar_punct = '،؛؟»«'
        text = text.translate(str.maketrans("", "", string.punctuation + ar_punct))
        
        # Tokenization
        tokens = text.split()
        
        # Stop-word removal and Stemming (stemming only for English words)
        clean_tokens = []
        for tok in tokens:
            if tok in ALL_STOP_WORDS or len(tok) < 2:
                continue
                
            # If it's Latin, stem it
            if re.match(r'[a-z]+', tok):
                tok = self.stemmer.stem(tok)
            
            clean_tokens.append(tok)
            
        return " ".join(clean_tokens)

    def fit_transform(self, texts):
        """Clean texts, fit the TF-IDF vectorizer, and return the matrix."""
        cleaned = [self.clean_text(t) for t in texts]
        features = self.vectorizer.fit_transform(cleaned)
        self._fitted = True
        return features

    def transform(self, texts):
        """Clean texts and transform with the already-fitted vectorizer."""
        if not self._fitted:
            raise RuntimeError("Call fit_transform() before transform().")
        cleaned = [self.clean_text(t) for t in texts]
        return self.vectorizer.transform(cleaned)

    def save(self, path):
        with open(path, "wb") as fh:
            pickle.dump(self.vectorizer, fh)

    def load(self, path):
        with open(path, "rb") as fh:
            self.vectorizer = pickle.load(fh)
        self._fitted = True


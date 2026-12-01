
import re
import unicodedata

def clean_text(text):
    """Normalize and clean a marine-awareness text passage."""
    if not isinstance(text, str):
        return ""

    text = unicodedata.normalize("NFKC", text)
    text = text.lower()
    text = re.sub(r"https?://\S+|www\.\S+", "", text)
    text = re.sub(r"[^a-z0-9\s.,!?'-]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()

def tokenize(text):
    """Tokenize text into simple word tokens."""
    cleaned = clean_text(text)
    return re.findall(r"\b[a-z0-9]+(?:'[a-z]+)?\b", cleaned)

def split_sentences(text):
    """Basic sentence segmentation."""
    if not isinstance(text, str):
        return []

    sentences = re.split(r"(?<=[.!?])\s+", text.strip())
    return [s.strip() for s in sentences if s.strip()]

def preprocess_corpus(df, text_column="text"):
    """Clean passages and add token and sentence counts."""
    result = df.copy()

    result["clean_text"] = result[text_column].apply(clean_text)
    result["tokens"] = result["clean_text"].apply(tokenize)
    result["token_count"] = result["tokens"].apply(len)
    result["sentence_count"] = result[text_column].apply(
        lambda text: len(split_sentences(text))
    )

    return result

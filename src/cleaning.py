"""Text cleaning, copied from the data notebook (Part 1).

The app must clean a new comment the same way as the training data.
"""
import re


def clean_text(text):
    """Used for Qwen and Llama."""
    text = re.sub(r"https?://\S+", " ", text)      # remove links
    text = re.sub(r"@\w+-\w+", "@user", text)      # hide user IDs
    text = re.sub(r"\?{2,}", " ", text)            # remove broken emojis
    text = re.sub(r"\s+", " ", text)               # remove extra spaces
    return text.strip()


def clean_for_tfidf(text):
    """Extra cleaning, used for the TF-IDF baseline only."""
    text = text.lower()                                  # Banjir -> banjir
    text = text.replace("@user", " ").replace("#", " ")
    text = re.sub(r"(\w)\1{2,}", r"\1\1", text)          # wooooo -> woo
    text = re.sub(r"\s+", " ", text)
    return text.strip()

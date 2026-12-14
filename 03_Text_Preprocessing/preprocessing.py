import re
contractions = {
    "don't": "do not",
    "can't": "cannot",
    "won't": "will not",
    "i'm": "i am",
    "you're": "you are",
    "it's": "it is",
    "i've": "i have",
    "we'll": "we will",
    "they're": "they are",
    "isn't": "is not",
    "aren't": "are not"
}
def remove_html(text):
    return re.sub(r'<.*?>', '', text)
def handle_urls(text):
    return re.sub(
        r'https?://\S+|www\.\S+',
        ' URLTOKEN ',
        text
    )
def handle_emails(text):
    return re.sub(
        r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b',
        ' EMAILTOKEN ',
        text
    )
def expand_contractions(text):
    words = text.split()
    expanded_words = []
    for word in words:
        if word in contractions:
            expanded_words.append(contractions[word])
        else:
            expanded_words.append(word)
    return ' '.join(expanded_words)
def normalize_punctuation(text):
    text = re.sub(r'!{2,}', '!', text)
    text = re.sub(r'\?{2,}', '?', text)
    text = re.sub(r'\.{2,}', '.', text)
    return text
def remove_special_characters(text):
    return re.sub(
        r'[^a-zA-Z0-9£$€₹!?.,\s]',
        '',
        text
    )
def remove_extra_spaces(text):
    return re.sub(r'\s+', ' ', text).strip()
def preprocess_text(text):
    text = str(text)
    text = text.lower()
    text = remove_html(text)
    text = handle_urls(text)
    text = handle_emails(text)
    text = expand_contractions(text)
    text = normalize_punctuation(text)
    text = remove_special_characters(text)
    text = remove_extra_spaces(text)
    return text
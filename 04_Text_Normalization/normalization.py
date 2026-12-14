#  SMS GUARDIAN - TEXT NORMALIZATION
# Purpose: Reusable NLP normalization functions
import nltk
from nltk.tokenize import TreebankWordTokenizer
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from nltk.stem import SnowballStemmer
from nltk.stem import WordNetLemmatizer

# Initialize NLP tools

tokenizer = TreebankWordTokenizer()
porter = PorterStemmer()
snowball = SnowballStemmer('english')
lemmatizer = WordNetLemmatizer()

# Load stopwords and preserve negations

stop_words = set(stopwords.words('english'))
important_words = {'no', 'not', 'nor', 'never'}
stop_words = stop_words - important_words

# 1. Tokenization

def tokenize_text(text):
    return tokenizer.tokenize(str(text))

# 2. Stopword removal

def remove_stopwords(tokens):
    return [
        word for word in tokens
        if word not in stop_words
    ]

# 3. Porter stemming

def porter_stemming(tokens):
    return [
        porter.stem(word)
        for word in tokens
    ]

# 4. Snowball stemming

def snowball_stemming(tokens):
    return [
        snowball.stem(word)
        for word in tokens
    ]

# 5. Lemmatization

def lemmatize_text(tokens):
    return [
        lemmatizer.lemmatize(word)
        for word in tokens
    ]

# 6. Complete normalization pipeline

def normalize_text(text):
    tokens = tokenize_text(text)
    tokens = remove_stopwords(tokens)
    tokens = lemmatize_text(tokens)
    return ' '.join(tokens)

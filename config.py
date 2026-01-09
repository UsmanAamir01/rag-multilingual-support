"""
Configuration settings for the RAG system
"""

# Vector Store Settings
VECTOR_STORE_PATH = "vector_store"
EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-mpnet-base-v2"

# Retrieval Settings
DEFAULT_K = 5  # Number of documents to retrieve
SIMILARITY_THRESHOLD = 0.7  # Minimum similarity score
SEMANTIC_WEIGHT = 0.7  # Weight for semantic vs keyword search

# Dataset Settings
DATASET_DIR = "dataset"
ENGLISH_DATASET = "english_support_dataset.csv"
HINDI_DATASET = "hindi_support_dataset.csv"

# LLM Settings
LLM_MODEL = "gpt-3.5-turbo"
LLM_TEMPERATURE = 0.7
LLM_MAX_TOKENS = 500

# Language Detection Settings
HINGLISH_KEYWORDS = ['hai', 'mera', 'kya', 'nahi', 'kahan', 'kaise', 'abhi', 'kar', 'ho']

# Support Domain Keywords
SUPPORT_DOMAINS = [
    'order', 'delivery', 'shipping', 'tracking', 'package',
    'billing', 'payment', 'refund', 'charge', 'invoice', 'price',
    'account', 'login', 'password', 'profile', 'register', 'signup',
    'product', 'item', 'feature', 'quality', 'specification',
    'return', 'exchange', 'replacement', 'warranty',
    'technical', 'error', 'bug', 'issue', 'problem', 'not working'
]

# Tag Keywords for Auto-tagging
TAG_KEYWORDS = {
    'order': ['order', 'delivery', 'shipped', 'tracking', 'package'],
    'billing': ['bill', 'payment', 'charge', 'refund', 'invoice', 'price'],
    'account': ['account', 'login', 'password', 'profile', 'register'],
    'product': ['product', 'item', 'feature', 'quality', 'specification'],
    'return': ['return', 'exchange', 'replacement', 'warranty'],
    'technical': ['not working', 'error', 'bug', 'issue', 'problem']
}

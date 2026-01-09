# RAG-Based Customer Support System

A multilingual customer support chatbot using Retrieval-Augmented Generation (RAG) for English, Hindi, and Hinglish queries.

## Features

- **Multilingual Support**: Handles English, Hindi (Devanagari), and Hinglish (Roman Hindi)
- **RAG Architecture**: Retrieves relevant context from knowledge base before generating responses
- **Vector Search**: Uses sentence-transformers and FAISS for semantic similarity search
- **Hybrid Retrieval**: Combines semantic search with keyword matching
- **Flexible Generation**: Supports both rule-based and LLM-based response generation
- **Domain-Aware**: Filters out-of-scope questions and redirects to support topics
- **Privacy-Conscious**: Avoids asking for sensitive information

## Project Structure

```
RAG_Project/
├── dataset/
│   ├── english_support_dataset.csv
│   └── hindi_support_dataset.csv
├── vector_store/                 # Generated vector index (created on first run)
├── data_loader.py                # Data loading and preprocessing
├── vector_store.py               # Embedding generation and FAISS search
├── support_assistant.py          # Main assistant logic
├── main.py                       # Main entry point
├── example.py                    # Usage examples
├── config.py                     # Configuration settings
├── requirements.txt              # Python dependencies
├── .env.example                  # Environment variables template
└── README.md                     # This file
```

## Installation

1. **Clone or download this project**

2. **Download the Dataset**:

   Download the customer support conversations dataset from Kaggle:

   **[Customer Service Conversations in English & Hindi](https://www.kaggle.com/datasets/omenkj/customer-service-conversations-in-english-hindi)**

   After downloading, extract the CSV files and place them in the `dataset/` folder:

   ```
   dataset/
   ├── english_support_dataset.csv
   └── hindi_support_dataset.csv
   ```

3. **Install dependencies**:

   ```bash
   pip install -r requirements.txt
   ```

4. **Optional: Set up OpenAI API** (for LLM-based generation):
   ```bash
   cp .env.example .env
   # Edit .env and add your OpenAI API key
   ```

## Quick Start

### 1. Build Knowledge Base and Run Interactive Chat

```bash
python main.py interactive
```

This will:

- Load and preprocess the datasets
- Generate embeddings and build FAISS index
- Start an interactive chat session

**Note**: First run will take some time to build the index. Subsequent runs will load the existing index.

### 2. Test with Sample Queries

```bash
python main.py test
```

Runs predefined test queries in English, Hindi, and Hinglish.

### 3. Run Examples

```bash
# Rule-based generation (no API key needed)
python example.py basic

# With OpenAI LLM (requires API key)
python example.py openai

# Retrieval demonstration
python example.py retrieval

# Multilingual capabilities
python example.py multilingual
```

## Usage

### Interactive Mode

```python
from data_loader import SupportDataLoader
from vector_store import VectorStore
from support_assistant import SupportAssistant

# Load or build vector store
vector_store = VectorStore(index_path="vector_store")

if not vector_store.load_index():
    # Build from scratch
    loader = SupportDataLoader()
    data = loader.load_data()
    data = loader.preprocess()
    documents = loader.get_documents()
    vector_store.build_index(documents)
    vector_store.save_index()

# Create assistant
assistant = SupportAssistant(
    vector_store=vector_store,
    use_llm=False  # Set to True for LLM-based generation
)

# Answer a query
result = assistant.answer("Where is my order?")
print(result['response'])
```

### With OpenAI Integration

```python
from openai import OpenAI
from support_assistant import SupportAssistant
from vector_store import VectorStore

# Initialize OpenAI client
client = OpenAI(api_key="your-api-key")

# Create assistant with LLM
assistant = SupportAssistant(
    vector_store=vector_store,
    use_llm=True,
    llm_client=client
)

# Conversation with history
conversation_history = []
result = assistant.answer(
    query="My payment failed",
    conversation_history=conversation_history
)

print(result['response'])
```

## Configuration

Edit [config.py](config.py) to customize:

- **Embedding Model**: Change `EMBEDDING_MODEL` for different languages or accuracy
- **Retrieval Settings**: Adjust `DEFAULT_K`, `SIMILARITY_THRESHOLD`
- **LLM Settings**: Configure model, temperature, max tokens
- **Support Domains**: Add or modify supported topics

## Dataset Format

The CSV files should have columns for:

- User query/question
- Agent response/answer
- Optional: language, tags, category

The data loader will automatically detect and standardize column names.

## Performance Optimization

### For Large Datasets

1. **Use sample during development**:

   ```python
   data = loader.load_data(sample_size=1000)
   ```

2. **Increase batch size for faster indexing**:

   ```python
   vector_store.build_index(documents, batch_size=64)
   ```

3. **Use GPU for embeddings** (if available):
   ```python
   # Install: pip install sentence-transformers[gpu]
   # Automatically uses GPU if available
   ```

### Memory Management

For very large datasets (>100K documents), consider:

- Using `faiss-gpu` instead of `faiss-cpu`
- Implementing chunking for embedding generation
- Using approximate nearest neighbor search (IVF index)

## Advanced Features

### Custom Response Templates

Modify `generate_response_rule_based()` in [support_assistant.py](support_assistant.py) to customize response templates.

### Add More Languages

1. Ensure your embedding model supports the language
2. Update language detection logic in `detect_language()`
3. Add language-specific response templates

### Integrate Different LLMs

```python
# Example with Hugging Face
from transformers import pipeline

generator = pipeline('text-generation', model='your-model')

# Modify generate_response_with_llm() to use your LLM
```

## Example Queries

**English**:

- "Where is my order?"
- "How do I get a refund?"
- "My payment failed, what should I do?"

**Hindi**:

- "मेरा ऑर्डर कहाँ है?"
- "मुझे रिफंड कैसे मिलेगा?"
- "पेमेंट नहीं हो रहा है"

**Hinglish**:

- "Mera order kahan hai?"
- "Refund kaise milega?"
- "Payment nahi ho raha, kya karu?"

## Troubleshooting

### "Files above 50MB cannot be synchronized"

This is normal for large CSV files. The system will still work - it just means VS Code won't sync them. The data loader reads them directly from disk.

### Out of Memory

Reduce `sample_size` or `batch_size`:

```python
data = loader.load_data(sample_size=5000)
vector_store.build_index(documents, batch_size=16)
```

### Slow Retrieval

The first query after loading is slower due to model initialization. Subsequent queries are much faster.

### Language Detection Issues

For mixed-language queries, the system defaults to Hinglish. You can explicitly specify language in advanced usage.

## Contributing

To extend this system:

1. Add new data sources in `data_loader.py`
2. Customize retrieval logic in `vector_store.py`
3. Add response generation strategies in `support_assistant.py`
4. Create new example scripts in `example.py`

## License

This project is for educational purposes. Modify and use as needed.

## Dependencies

- `pandas`: Data manipulation
- `numpy`: Numerical operations
- `sentence-transformers`: Multilingual embeddings
- `faiss-cpu`: Vector similarity search
- `langdetect`: Language detection
- `openai`: Optional, for LLM integration
- `python-dotenv`: Environment variable management

## Notes

- The system uses `paraphrase-multilingual-mpnet-base-v2` model which supports 50+ languages including English and Hindi
- FAISS IndexFlatIP is used for exact cosine similarity search
- The system prioritizes responses from the same language as the query when possible
- Conversation history is limited to last 3 turns to manage context window

## Contact & Support

For issues or questions about this implementation, please check the code comments or modify as needed for your use case.

---

**Happy coding! 🚀**

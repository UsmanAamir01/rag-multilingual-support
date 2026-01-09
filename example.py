"""
Example usage with OpenAI integration
Shows how to use the system with LLM for advanced response generation
"""

import os
from dotenv import load_dotenv
from openai import OpenAI
from data_loader import SupportDataLoader
from vector_store import VectorStore
from support_assistant import SupportAssistant


def example_with_openai():
    """
    Example using OpenAI for response generation
    """
    # Load environment variables
    load_dotenv()
    
    # Check for API key
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        print("Warning: OPENAI_API_KEY not found in environment variables.")
        print("Please create a .env file with your OpenAI API key:")
        print("OPENAI_API_KEY=sk-your-api-key-here")
        print("\nFalling back to rule-based generation...")
        return example_without_llm()
    
    # Initialize OpenAI client
    client = OpenAI(api_key=api_key)
    
    # Load or build vector store
    vector_store = VectorStore(index_path="vector_store")
    
    if not vector_store.load_index():
        print("Building knowledge base...")
        loader = SupportDataLoader()
        data = loader.load_data(sample_size=1000)
        data = loader.preprocess()
        documents = loader.get_documents()
        vector_store.build_index(documents)
        vector_store.save_index()
    
    # Create assistant with LLM
    assistant = SupportAssistant(
        vector_store=vector_store,
        use_llm=True,
        llm_client=client
    )
    
    # Test queries
    queries = [
        "My order hasn't arrived yet. What should I do?",
        "Mera payment fail ho gaya, ab kya karu?",
        "How can I change my delivery address?",
    ]
    
    print("\n" + "=" * 60)
    print("TESTING WITH OPENAI LLM")
    print("=" * 60)
    
    for query in queries:
        print(f"\nUser: {query}")
        result = assistant.answer(query)
        print(f"Assistant: {result['response']}")
        print(f"[Language: {result['language']}, Retrieved: {result['num_retrieved']} docs]")


def example_without_llm():
    """
    Example using rule-based generation (no API key required)
    """
    # Load or build vector store
    vector_store = VectorStore(index_path="vector_store")
    
    if not vector_store.load_index():
        print("Building knowledge base...")
        loader = SupportDataLoader()
        data = loader.load_data(sample_size=1000)
        data = loader.preprocess()
        documents = loader.get_documents()
        vector_store.build_index(documents)
        vector_store.save_index()
    
    # Create assistant without LLM
    assistant = SupportAssistant(
        vector_store=vector_store,
        use_llm=False
    )
    
    # Test queries
    queries = [
        "Where is my package?",
        "मेरा पैकेज कहाँ है?",
        "Mera order late ho gaya hai",
        "How do I return an item?",
        "Refund kab milega?",
    ]
    
    print("\n" + "=" * 60)
    print("TESTING WITH RULE-BASED GENERATION")
    print("=" * 60)
    
    conversation_history = []
    
    for query in queries:
        print(f"\n{'-' * 60}")
        print(f"User: {query}")
        
        result = assistant.answer(query, conversation_history)
        
        print(f"Assistant: {result['response']}")
        print(f"[Language: {result['language']}, Retrieved: {result['num_retrieved']} docs]")
        
        if result['retrieved_docs']:
            print(f"\nMost similar query: {result['retrieved_docs'][0]['user_query'][:80]}...")
        
        # Update conversation history
        conversation_history.append({'role': 'user', 'content': query})
        conversation_history.append({'role': 'assistant', 'content': result['response']})


def example_retrieval_only():
    """
    Example showing just the retrieval component
    """
    print("\n" + "=" * 60)
    print("RETRIEVAL EXAMPLE")
    print("=" * 60)
    
    # Load vector store
    vector_store = VectorStore(index_path="vector_store")
    
    if not vector_store.load_index():
        print("Please run main.py first to build the knowledge base.")
        return
    
    # Test retrieval
    queries = [
        "track my order",
        "payment problem",
        "refund kaise mile",
    ]
    
    for query in queries:
        print(f"\n{'-' * 60}")
        print(f"Query: {query}")
        print(f"{'-' * 60}")
        
        results = vector_store.search(query, k=3)
        
        for i, doc in enumerate(results, 1):
            print(f"\n{i}. Score: {doc['similarity_score']:.3f}")
            print(f"   Query: {doc['user_query'][:100]}...")
            print(f"   Language: {doc['language']}")
            print(f"   Tags: {doc['tags']}")


def example_multilingual():
    """
    Example demonstrating multilingual capabilities
    """
    print("\n" + "=" * 60)
    print("MULTILINGUAL SUPPORT EXAMPLE")
    print("=" * 60)
    
    vector_store = VectorStore(index_path="vector_store")
    
    if not vector_store.load_index():
        print("Please run main.py first to build the knowledge base.")
        return
    
    assistant = SupportAssistant(vector_store=vector_store, use_llm=False)
    
    # Same query in different languages
    queries = {
        "English": "Where is my order?",
        "Hindi": "मेरा ऑर्डर कहाँ है?",
        "Hinglish": "Mera order kahan hai?",
        "Mixed": "My order ka status kya hai?"
    }
    
    for lang, query in queries.items():
        print(f"\n{'-' * 60}")
        print(f"{lang}: {query}")
        
        result = assistant.answer(query)
        
        print(f"Detected: {result['language']}")
        print(f"Response: {result['response'][:200]}...")


if __name__ == "__main__":
    import sys
    
    example_type = sys.argv[1] if len(sys.argv) > 1 else "basic"
    
    if example_type == "openai":
        example_with_openai()
    elif example_type == "retrieval":
        example_retrieval_only()
    elif example_type == "multilingual":
        example_multilingual()
    else:
        example_without_llm()
    
    print("\n" + "=" * 60)
    print("Examples:")
    print("  python example.py basic       - Rule-based generation")
    print("  python example.py openai      - With OpenAI LLM")
    print("  python example.py retrieval   - Just retrieval demo")
    print("  python example.py multilingual - Language detection demo")
    print("=" * 60)

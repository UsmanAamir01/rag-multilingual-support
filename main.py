"""
Main script to build and run the RAG-based customer support system
"""

import os
import sys
from data_loader import SupportDataLoader
from vector_store import VectorStore
from support_assistant import SupportAssistant


def build_knowledge_base(sample_size=None, force_rebuild=False):
    """
    Build the vector knowledge base from datasets
    
    Args:
        sample_size: Number of records to load from each file (None for all)
        force_rebuild: Whether to rebuild even if index exists
        
    Returns:
        VectorStore instance
    """
    print("=" * 60)
    print("BUILDING KNOWLEDGE BASE")
    print("=" * 60)
    
    vector_store = VectorStore(
        model_name="sentence-transformers/paraphrase-multilingual-mpnet-base-v2",
        index_path="vector_store"
    )
    
    # Check if index already exists
    if not force_rebuild and vector_store.load_index():
        print("\n✓ Using existing vector index")
        return vector_store
    
    print("\nLoading and preprocessing data...")
    
    # Load data
    loader = SupportDataLoader(dataset_dir="dataset")
    data = loader.load_data(sample_size=sample_size)
    data = loader.preprocess()
    
    # Get statistics
    stats = loader.get_stats()
    print("\n" + "=" * 60)
    print("DATASET STATISTICS")
    print("=" * 60)
    for key, value in stats.items():
        if key != 'sample_query':  # Don't print full query
            print(f"{key}: {value}")
    
    # Convert to documents
    documents = loader.get_documents()
    
    # Build vector index
    print("\n" + "=" * 60)
    print("BUILDING VECTOR INDEX")
    print("=" * 60)
    vector_store.build_index(documents, batch_size=32)
    
    # Save index
    vector_store.save_index()
    
    return vector_store


def interactive_chat(assistant: SupportAssistant):
    """
    Run interactive chat session
    
    Args:
        assistant: SupportAssistant instance
    """
    print("\n" + "=" * 60)
    print("CUSTOMER SUPPORT ASSISTANT - INTERACTIVE MODE")
    print("=" * 60)
    print("\nYou can ask questions in:")
    print("  - English: 'Where is my order?'")
    print("  - Hindi: 'मेरा ऑर्डर कहाँ है?'")
    print("  - Hinglish: 'Mera order kahan hai?'")
    print("\nType 'quit' or 'exit' to end the conversation.")
    print("=" * 60 + "\n")
    
    conversation_history = []
    
    while True:
        try:
            # Get user input
            user_input = input("\nYou: ").strip()
            
            if not user_input:
                continue
            
            if user_input.lower() in ['quit', 'exit', 'bye']:
                print("\nAssistant: Thank you for contacting support. Have a great day!")
                print("           धन्यवाद! आपका दिन शुभ हो!")
                break
            
            # Get response
            result = assistant.answer(
                query=user_input,
                conversation_history=conversation_history,
                k=5
            )
            
            # Display response
            print(f"\nAssistant: {result['response']}")
            
            # Show debug info
            if result['num_retrieved'] > 0:
                print(f"\n[Debug: Retrieved {result['num_retrieved']} relevant documents, Language: {result['language']}]")
            
            # Update conversation history
            conversation_history.append({
                'role': 'user',
                'content': user_input
            })
            conversation_history.append({
                'role': 'assistant',
                'content': result['response']
            })
            
            # Keep only last 6 messages (3 turns)
            if len(conversation_history) > 6:
                conversation_history = conversation_history[-6:]
                
        except KeyboardInterrupt:
            print("\n\nExiting...")
            break
        except Exception as e:
            print(f"\nError: {e}")
            print("Please try again.")


def test_queries(assistant: SupportAssistant):
    """
    Test the assistant with sample queries
    
    Args:
        assistant: SupportAssistant instance
    """
    print("\n" + "=" * 60)
    print("TESTING SAMPLE QUERIES")
    print("=" * 60)
    
    test_cases = [
        "Where is my order?",
        "मेरा ऑर्डर कहाँ है?",
        "Mera order track kaise karu?",
        "How do I get a refund?",
        "Payment nahi ho raha hai",
        "मुझे रिफंड कैसे मिलेगा?",
        "What is your return policy?",
        "Tell me a joke",  # Out of scope
    ]
    
    for i, query in enumerate(test_cases, 1):
        print(f"\n{'-' * 60}")
        print(f"Test {i}: {query}")
        print(f"{'-' * 60}")
        
        result = assistant.answer(query, k=3)
        
        print(f"Language: {result['language']}")
        print(f"Support-related: {result['is_support_related']}")
        print(f"Retrieved docs: {result['num_retrieved']}")
        print(f"\nResponse:\n{result['response']}")
        
        if result['retrieved_docs']:
            print(f"\nTop matched query: {result['retrieved_docs'][0]['user_query'][:100]}...")


def main():
    """Main entry point"""
    print("\n" + "=" * 60)
    print("RAG-BASED CUSTOMER SUPPORT SYSTEM")
    print("=" * 60)
    
    # Parse command line arguments
    mode = sys.argv[1] if len(sys.argv) > 1 else "interactive"
    
    # Build knowledge base
    # For testing: use sample_size=1000 to load only 1000 records per file
    # For production: use sample_size=None to load all records
    print("\nNote: Using sample_size=1000 for faster testing.")
    print("      Set sample_size=None in code to load full dataset.\n")
    
    vector_store = build_knowledge_base(
        sample_size=1000,  # Change to None for full dataset
        force_rebuild=False
    )
    
    # Create assistant
    print("\n" + "=" * 60)
    print("INITIALIZING SUPPORT ASSISTANT")
    print("=" * 60)
    
    assistant = SupportAssistant(
        vector_store=vector_store,
        use_llm=False  # Set to True and provide llm_client for LLM-based generation
    )
    
    print("\n✓ Assistant ready!")
    
    # Run in specified mode
    if mode == "test":
        test_queries(assistant)
    elif mode == "interactive":
        interactive_chat(assistant)
    else:
        print(f"\nUnknown mode: {mode}")
        print("Usage: python main.py [interactive|test]")
        sys.exit(1)


if __name__ == "__main__":
    main()

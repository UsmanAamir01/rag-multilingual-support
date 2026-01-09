"""
Vector Store Module
Handles embedding generation and similarity search for RAG retrieval
"""

import os
import pickle
from typing import List, Dict, Optional, Tuple
import numpy as np
from sentence_transformers import SentenceTransformer
import faiss
from tqdm import tqdm


class VectorStore:
    """
    Vector store for semantic search using FAISS and Sentence Transformers
    """
    
    def __init__(
        self, 
        model_name: str = "sentence-transformers/paraphrase-multilingual-mpnet-base-v2",
        index_path: str = "vector_store"
    ):
        """
        Initialize vector store
        
        Args:
            model_name: Name of the sentence-transformers model (multilingual for Hindi+English)
            index_path: Directory to save/load the vector index
        """
        self.model_name = model_name
        self.index_path = index_path
        os.makedirs(index_path, exist_ok=True)
        
        print(f"Loading embedding model: {model_name}")
        self.encoder = SentenceTransformer(model_name)
        self.dimension = self.encoder.get_sentence_embedding_dimension()
        
        self.index = None
        self.documents = None
        
    def build_index(self, documents: List[Dict], batch_size: int = 32):
        """
        Build FAISS index from documents
        
        Args:
            documents: List of document dictionaries with 'content' field
            batch_size: Batch size for embedding generation
        """
        print(f"\nBuilding vector index for {len(documents)} documents...")
        
        self.documents = documents
        
        # Extract text to embed
        texts = [doc['content'] for doc in documents]
        
        # Generate embeddings in batches
        print("Generating embeddings...")
        embeddings = []
        
        for i in tqdm(range(0, len(texts), batch_size)):
            batch = texts[i:i + batch_size]
            batch_embeddings = self.encoder.encode(
                batch,
                show_progress_bar=False,
                convert_to_numpy=True
            )
            embeddings.append(batch_embeddings)
        
        embeddings = np.vstack(embeddings).astype('float32')
        
        # Create FAISS index
        print("Creating FAISS index...")
        self.index = faiss.IndexFlatIP(self.dimension)  # Inner Product (cosine similarity)
        
        # Normalize embeddings for cosine similarity
        faiss.normalize_L2(embeddings)
        
        # Add to index
        self.index.add(embeddings)
        
        print(f"✓ Index built with {self.index.ntotal} vectors")
        
    def save_index(self):
        """Save the FAISS index and documents to disk"""
        print(f"\nSaving index to {self.index_path}...")
        
        # Save FAISS index
        index_file = os.path.join(self.index_path, "faiss.index")
        faiss.write_index(self.index, index_file)
        
        # Save documents
        docs_file = os.path.join(self.index_path, "documents.pkl")
        with open(docs_file, 'wb') as f:
            pickle.dump(self.documents, f)
        
        # Save metadata
        metadata = {
            'model_name': self.model_name,
            'dimension': self.dimension,
            'num_documents': len(self.documents)
        }
        metadata_file = os.path.join(self.index_path, "metadata.pkl")
        with open(metadata_file, 'wb') as f:
            pickle.dump(metadata, f)
        
        print("✓ Index saved successfully")
        
    def load_index(self) -> bool:
        """
        Load the FAISS index and documents from disk
        
        Returns:
            True if loaded successfully, False otherwise
        """
        index_file = os.path.join(self.index_path, "faiss.index")
        docs_file = os.path.join(self.index_path, "documents.pkl")
        metadata_file = os.path.join(self.index_path, "metadata.pkl")
        
        if not all(os.path.exists(f) for f in [index_file, docs_file, metadata_file]):
            print("Index files not found. Please build the index first.")
            return False
        
        print(f"Loading index from {self.index_path}...")
        
        # Load FAISS index
        self.index = faiss.read_index(index_file)
        
        # Load documents
        with open(docs_file, 'rb') as f:
            self.documents = pickle.load(f)
        
        # Load and verify metadata
        with open(metadata_file, 'rb') as f:
            metadata = pickle.load(f)
        
        if metadata['model_name'] != self.model_name:
            print(f"Warning: Index was built with {metadata['model_name']}, but using {self.model_name}")
        
        print(f"✓ Loaded index with {len(self.documents)} documents")
        return True
        
    def search(
        self, 
        query: str, 
        k: int = 5,
        language_filter: Optional[str] = None,
        tag_filter: Optional[str] = None
    ) -> List[Dict]:
        """
        Search for similar documents
        
        Args:
            query: Search query text
            k: Number of results to return
            language_filter: Filter by language ('english', 'hindi', or None for all)
            tag_filter: Filter by tag (e.g., 'order', 'billing')
            
        Returns:
            List of relevant documents with similarity scores
        """
        if self.index is None or self.documents is None:
            raise ValueError("Index not built or loaded. Call build_index() or load_index() first.")
        
        # Generate query embedding
        query_embedding = self.encoder.encode(
            [query],
            convert_to_numpy=True
        ).astype('float32')
        
        # Normalize for cosine similarity
        faiss.normalize_L2(query_embedding)
        
        # Search - retrieve more candidates for filtering
        search_k = k * 5 if (language_filter or tag_filter) else k
        distances, indices = self.index.search(query_embedding, search_k)
        
        # Prepare results
        results = []
        for idx, score in zip(indices[0], distances[0]):
            if idx < len(self.documents):
                doc = self.documents[idx].copy()
                doc['similarity_score'] = float(score)
                
                # Apply filters
                if language_filter and doc.get('language') != language_filter:
                    continue
                
                if tag_filter and tag_filter.lower() not in doc.get('tags', '').lower():
                    continue
                
                results.append(doc)
                
                if len(results) >= k:
                    break
        
        return results
    
    def get_stats(self) -> Dict:
        """Get statistics about the vector store"""
        if self.index is None or self.documents is None:
            return {"error": "Index not initialized"}
        
        stats = {
            'total_vectors': self.index.ntotal,
            'dimension': self.dimension,
            'model': self.model_name,
            'total_documents': len(self.documents)
        }
        
        return stats


class HybridRetriever:
    """
    Hybrid retriever combining semantic search with keyword matching
    """
    
    def __init__(self, vector_store: VectorStore):
        """
        Initialize hybrid retriever
        
        Args:
            vector_store: VectorStore instance
        """
        self.vector_store = vector_store
        
    def retrieve(
        self,
        query: str,
        k: int = 5,
        language_filter: Optional[str] = None,
        semantic_weight: float = 0.7
    ) -> List[Dict]:
        """
        Retrieve documents using hybrid approach
        
        Args:
            query: User query
            k: Number of results to return
            language_filter: Filter by language
            semantic_weight: Weight for semantic search (0-1), remainder for keyword
            
        Returns:
            List of relevant documents
        """
        # Get semantic search results
        semantic_results = self.vector_store.search(
            query=query,
            k=k * 2,  # Get more candidates for re-ranking
            language_filter=language_filter
        )
        
        # Keyword-based scoring (simple BM25-like approach)
        query_terms = set(query.lower().split())
        
        for doc in semantic_results:
            # Count keyword matches
            content_terms = set(doc['user_query'].lower().split())
            keyword_score = len(query_terms & content_terms) / max(len(query_terms), 1)
            
            # Combine scores
            semantic_score = doc['similarity_score']
            doc['final_score'] = (semantic_weight * semantic_score + 
                                 (1 - semantic_weight) * keyword_score)
        
        # Re-rank by final score
        semantic_results.sort(key=lambda x: x['final_score'], reverse=True)
        
        return semantic_results[:k]


if __name__ == "__main__":
    # Test the vector store
    print("=== Testing Vector Store ===\n")
    
    # Sample documents
    test_docs = [
        {
            'id': 0,
            'user_query': 'Where is my order?',
            'agent_response': 'You can track your order using the tracking number sent to your email.',
            'language': 'english',
            'tags': 'order, tracking',
            'content': 'Query: Where is my order?\nResponse: You can track your order using the tracking number sent to your email.'
        },
        {
            'id': 1,
            'user_query': 'Mera order kahan hai?',
            'agent_response': 'Aap apne order ko email mein bheje gaye tracking number se track kar sakte hain.',
            'language': 'hindi',
            'tags': 'order, tracking',
            'content': 'Query: Mera order kahan hai?\nResponse: Aap apne order ko email mein bheje gaye tracking number se track kar sakte hain.'
        }
    ]
    
    # Create vector store
    vs = VectorStore()
    vs.build_index(test_docs)
    
    # Test search
    print("\n=== Test Search ===")
    results = vs.search("track my package", k=2)
    
    for i, result in enumerate(results):
        print(f"\nResult {i+1} (Score: {result['similarity_score']:.3f}):")
        print(f"Query: {result['user_query']}")
        print(f"Language: {result['language']}")

"""
Data Loader Module
Handles loading and preprocessing of customer support datasets (English and Hindi)
"""

import pandas as pd
import os
from typing import List, Dict, Optional
from tqdm import tqdm


class SupportDataLoader:
    """Load and preprocess customer support datasets"""
    
    def __init__(self, dataset_dir: str = "dataset"):
        """
        Initialize the data loader
        
        Args:
            dataset_dir: Directory containing the CSV files
        """
        self.dataset_dir = dataset_dir
        self.english_file = os.path.join(dataset_dir, "english_support_dataset.csv")
        self.hindi_file = os.path.join(dataset_dir, "hindi_support_dataset.csv")
        self.data = None
        
    def load_data(self, sample_size: Optional[int] = None) -> pd.DataFrame:
        """
        Load both English and Hindi datasets
        
        Args:
            sample_size: If specified, load only a sample of records from each file
            
        Returns:
            Combined DataFrame with all support conversations
        """
        print("Loading datasets...")
        
        dataframes = []
        
        # Load English dataset
        if os.path.exists(self.english_file):
            print(f"Loading English dataset from {self.english_file}")
            try:
                if sample_size:
                    df_en = pd.read_csv(self.english_file, nrows=sample_size)
                else:
                    df_en = pd.read_csv(self.english_file)
                df_en['language'] = 'english'
                dataframes.append(df_en)
                print(f"✓ Loaded {len(df_en)} English records")
            except Exception as e:
                print(f"Error loading English dataset: {e}")
        
        # Load Hindi dataset
        if os.path.exists(self.hindi_file):
            print(f"Loading Hindi dataset from {self.hindi_file}")
            try:
                if sample_size:
                    df_hi = pd.read_csv(self.hindi_file, nrows=sample_size)
                else:
                    df_hi = pd.read_csv(self.hindi_file)
                df_hi['language'] = 'hindi'
                dataframes.append(df_hi)
                print(f"✓ Loaded {len(df_hi)} Hindi records")
            except Exception as e:
                print(f"Error loading Hindi dataset: {e}")
        
        if not dataframes:
            raise ValueError("No datasets could be loaded!")
        
        # Combine datasets
        self.data = pd.concat(dataframes, ignore_index=True)
        print(f"\n✓ Total records loaded: {len(self.data)}")
        
        return self.data
    
    def preprocess(self) -> pd.DataFrame:
        """
        Clean and standardize the dataset
        
        Returns:
            Preprocessed DataFrame
        """
        if self.data is None:
            raise ValueError("Data not loaded yet. Call load_data() first.")
        
        print("\nPreprocessing data...")
        
        # Identify column names (datasets might have different naming conventions)
        # Common variations: user_query/query/question, agent_response/response/answer
        self.data.columns = [col.lower().strip() for col in self.data.columns]
        
        # Standardize column names
        column_mapping = {}
        
        # Find user query column
        for col in self.data.columns:
            if any(keyword in col for keyword in ['user', 'query', 'question', 'customer']):
                column_mapping[col] = 'user_query'
                break
        
        # Find agent response column
        for col in self.data.columns:
            if any(keyword in col for keyword in ['agent', 'response', 'answer', 'reply']):
                column_mapping[col] = 'agent_response'
                break
        
        # Apply column mapping if found
        if column_mapping:
            self.data.rename(columns=column_mapping, inplace=True)
        
        # Ensure required columns exist
        if 'user_query' not in self.data.columns or 'agent_response' not in self.data.columns:
            print("Warning: Standard columns not found. Available columns:", self.data.columns.tolist())
            # Try to use first two text columns as user_query and agent_response
            text_cols = self.data.select_dtypes(include=['object']).columns[:2]
            if len(text_cols) >= 2:
                self.data['user_query'] = self.data[text_cols[0]]
                self.data['agent_response'] = self.data[text_cols[1]]
                print(f"Using {text_cols[0]} as user_query and {text_cols[1]} as agent_response")
        
        # Remove duplicates
        original_size = len(self.data)
        self.data.drop_duplicates(subset=['user_query'], inplace=True)
        print(f"Removed {original_size - len(self.data)} duplicate queries")
        
        # Remove null values
        self.data.dropna(subset=['user_query', 'agent_response'], inplace=True)
        
        # Remove empty strings
        self.data = self.data[
            (self.data['user_query'].str.strip() != '') & 
            (self.data['agent_response'].str.strip() != '')
        ]
        
        # Add tags if not present
        if 'tags' not in self.data.columns:
            self.data['tags'] = self._auto_tag_conversations()
        
        print(f"✓ Final dataset size: {len(self.data)} records")
        
        return self.data
    
    def _auto_tag_conversations(self) -> List[str]:
        """
        Automatically tag conversations based on content keywords
        
        Returns:
            List of tags for each conversation
        """
        tags = []
        
        # Define keyword-based tagging rules
        tag_keywords = {
            'order': ['order', 'delivery', 'shipped', 'tracking', 'package'],
            'billing': ['bill', 'payment', 'charge', 'refund', 'invoice', 'price'],
            'account': ['account', 'login', 'password', 'profile', 'register'],
            'product': ['product', 'item', 'feature', 'quality', 'specification'],
            'return': ['return', 'exchange', 'replacement', 'warranty'],
            'technical': ['not working', 'error', 'bug', 'issue', 'problem']
        }
        
        for _, row in self.data.iterrows():
            query_lower = str(row['user_query']).lower()
            matched_tags = []
            
            for tag, keywords in tag_keywords.items():
                if any(keyword in query_lower for keyword in keywords):
                    matched_tags.append(tag)
            
            tags.append(', '.join(matched_tags) if matched_tags else 'general')
        
        return tags
    
    def get_documents(self) -> List[Dict]:
        """
        Convert DataFrame to list of documents for vector store
        
        Returns:
            List of dictionaries with document content and metadata
        """
        if self.data is None:
            raise ValueError("Data not loaded yet. Call load_data() and preprocess() first.")
        
        documents = []
        
        for idx, row in self.data.iterrows():
            doc = {
                'id': idx,
                'user_query': row['user_query'],
                'agent_response': row['agent_response'],
                'language': row.get('language', 'unknown'),
                'tags': row.get('tags', ''),
                # Combined text for embedding (query + response gives better semantic matching)
                'content': f"Query: {row['user_query']}\nResponse: {row['agent_response']}"
            }
            documents.append(doc)
        
        return documents
    
    def get_stats(self) -> Dict:
        """
        Get statistics about the loaded dataset
        
        Returns:
            Dictionary with dataset statistics
        """
        if self.data is None:
            return {"error": "No data loaded"}
        
        stats = {
            'total_records': len(self.data),
            'english_records': len(self.data[self.data['language'] == 'english']),
            'hindi_records': len(self.data[self.data['language'] == 'hindi']),
            'columns': self.data.columns.tolist(),
            'sample_query': self.data.iloc[0]['user_query'] if len(self.data) > 0 else None
        }
        
        if 'tags' in self.data.columns:
            all_tags = ', '.join(self.data['tags'].astype(str)).split(', ')
            tag_counts = pd.Series(all_tags).value_counts()
            stats['top_tags'] = tag_counts.head(10).to_dict()
        
        return stats


if __name__ == "__main__":
    # Test the data loader
    loader = SupportDataLoader()
    
    # Load a sample for testing
    data = loader.load_data(sample_size=1000)
    data = loader.preprocess()
    
    # Get statistics
    stats = loader.get_stats()
    print("\n=== Dataset Statistics ===")
    for key, value in stats.items():
        print(f"{key}: {value}")
    
    # Get documents
    docs = loader.get_documents()
    print(f"\n✓ Converted to {len(docs)} documents for vector store")
    print(f"\nSample document:")
    print(docs[0])

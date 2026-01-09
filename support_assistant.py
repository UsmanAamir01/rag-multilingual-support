"""
Customer Support Assistant
Implements RAG-based multilingual support assistant with specified behavioral rules
"""

import re
from typing import List, Dict, Optional, Tuple
from langdetect import detect, LangDetectException
from vector_store import VectorStore, HybridRetriever


class SupportAssistant:
    """
    Professional customer support assistant with RAG capabilities
    """
    
    def __init__(
        self,
        vector_store: VectorStore,
        use_llm: bool = False,
        llm_client = None
    ):
        """
        Initialize the support assistant
        
        Args:
            vector_store: VectorStore instance for retrieval
            use_llm: Whether to use LLM for generation (requires llm_client)
            llm_client: OpenAI or other LLM client for advanced generation
        """
        self.retriever = HybridRetriever(vector_store)
        self.use_llm = use_llm
        self.llm_client = llm_client
        
        # Support domains (for filtering out-of-scope questions)
        self.support_domains = [
            'order', 'delivery', 'shipping', 'tracking',
            'billing', 'payment', 'refund', 'charge', 'invoice',
            'account', 'login', 'password', 'profile', 'register',
            'product', 'item', 'return', 'exchange', 'warranty',
            'technical', 'error', 'bug', 'issue', 'problem'
        ]
        
    def detect_language(self, text: str) -> str:
        """
        Detect the language of the text
        
        Args:
            text: Input text
            
        Returns:
            'english', 'hindi', or 'hinglish'
        """
        try:
            # Check for Devanagari script
            if re.search(r'[\u0900-\u097F]', text):
                return 'hindi'
            
            # Use langdetect
            lang = detect(text)
            
            if lang == 'hi':
                return 'hindi'
            elif lang == 'en':
                # Check if it's Hinglish (English script but Hindi/mixed words)
                hinglish_keywords = ['hai', 'mera', 'kya', 'nahi', 'kahan', 'kaise', 'abhi']
                text_lower = text.lower()
                if any(keyword in text_lower for keyword in hinglish_keywords):
                    return 'hinglish'
                return 'english'
            else:
                return 'english'  # Default to English
                
        except LangDetectException:
            return 'english'
    
    def is_support_related(self, query: str) -> bool:
        """
        Check if the query is related to customer support
        
        Args:
            query: User query
            
        Returns:
            True if support-related, False otherwise
        """
        query_lower = query.lower()
        
        # Check for support domain keywords
        if any(domain in query_lower for domain in self.support_domains):
            return True
        
        # Common support phrases
        support_phrases = [
            'help', 'support', 'customer', 'service',
            'madad', 'sahayata', 'samasyā', 'samasya'
        ]
        
        if any(phrase in query_lower for phrase in support_phrases):
            return True
        
        # If asking about order/account/etc with ID or specific details
        if re.search(r'(order|account|invoice|tracking)\s*(id|number|#)', query_lower):
            return True
        
        return False
    
    def get_conversation_context(self, conversation_history: List[Dict]) -> str:
        """
        Format conversation history for context
        
        Args:
            conversation_history: List of previous messages
            
        Returns:
            Formatted context string
        """
        if not conversation_history:
            return ""
        
        context = []
        for msg in conversation_history[-3:]:  # Last 3 turns
            role = msg.get('role', 'user')
            content = msg.get('content', '')
            context.append(f"{role.capitalize()}: {content}")
        
        return "\n".join(context)
    
    def retrieve_context(
        self,
        query: str,
        language: str,
        k: int = 5
    ) -> List[Dict]:
        """
        Retrieve relevant context from knowledge base
        
        Args:
            query: User query
            language: Detected language
            k: Number of documents to retrieve
            
        Returns:
            List of relevant documents
        """
        # Map language to filter
        language_filter = None
        if language == 'english':
            language_filter = 'english'
        elif language in ['hindi', 'hinglish']:
            # For Hindi/Hinglish, search in both Hindi and mixed content
            language_filter = None  # Search all, then prioritize Hindi
        
        # Retrieve documents
        results = self.retriever.retrieve(
            query=query,
            k=k,
            language_filter=language_filter
        )
        
        # If Hinglish, prefer Hindi results but include English
        if language == 'hinglish' and results:
            hindi_results = [r for r in results if r.get('language') == 'hindi']
            english_results = [r for r in results if r.get('language') == 'english']
            # Mix: mostly Hindi, some English
            results = hindi_results[:3] + english_results[:2]
        
        return results
    
    def format_retrieved_context(self, documents: List[Dict]) -> str:
        """
        Format retrieved documents for prompt
        
        Args:
            documents: List of retrieved documents
            
        Returns:
            Formatted context string
        """
        if not documents:
            return "No relevant past conversations found."
        
        context_parts = []
        for i, doc in enumerate(documents, 1):
            context_parts.append(f"- Item {i}:")
            context_parts.append(f"  - user_query: {doc['user_query']}")
            context_parts.append(f"  - agent_response: {doc['agent_response']}")
            context_parts.append(f"  - language: {doc.get('language', 'unknown')}")
            context_parts.append(f"  - tags: {doc.get('tags', '')}")
            context_parts.append("")
        
        return "\n".join(context_parts)
    
    def generate_response_rule_based(
        self,
        query: str,
        language: str,
        retrieved_docs: List[Dict]
    ) -> str:
        """
        Generate response using rule-based approach (without LLM)
        
        Args:
            query: User query
            language: Detected language
            retrieved_docs: Retrieved relevant documents
            
        Returns:
            Generated response
        """
        if not retrieved_docs:
            # No relevant context found
            if language == 'hindi':
                return ("मुझे खेद है, मुझे आपके प्रश्न से संबंधित जानकारी नहीं मिली। "
                       "कृपया अधिक विवरण प्रदान करें या अपना ऑर्डर आईडी साझा करें।")
            elif language == 'hinglish':
                return ("Sorry, mujhe aapke question se related information nahi mili. "
                       "Please thoda aur detail provide karein ya apna order ID share karein.")
            else:
                return ("I couldn't find specific information about your query. "
                       "Could you please provide more details such as your order ID or email?")
        
        # Use the most relevant document's response
        best_match = retrieved_docs[0]
        
        # If similarity is very high (>0.8), return the response directly
        if best_match.get('final_score', 0) > 0.8 or best_match.get('similarity_score', 0) > 0.8:
            response = best_match['agent_response']
            
            # Add a follow-up question
            if language == 'hindi':
                response += "\n\nक्या मैं किसी और चीज़ में आपकी मदद कर सकता हूँ?"
            elif language == 'hinglish':
                response += "\n\nKya main kisi aur cheez mein aapki help kar sakta hoon?"
            else:
                response += "\n\nIs there anything else I can help you with?"
            
            return response
        
        # For moderate similarity, adapt the response
        base_response = best_match['agent_response']
        
        if language == 'hindi':
            adapted = f"{base_response}\n\nयदि यह आपकी समस्या का समाधान नहीं करता है, तो कृपया अधिक जानकारी प्रदान करें।"
        elif language == 'hinglish':
            adapted = f"{base_response}\n\nAgar yeh aapki problem solve nahi karta, toh please aur information provide karein."
        else:
            adapted = f"{base_response}\n\nIf this doesn't address your specific issue, please provide more details."
        
        return adapted
    
    def generate_response_with_llm(
        self,
        query: str,
        language: str,
        retrieved_docs: List[Dict],
        conversation_history: List[Dict]
    ) -> str:
        """
        Generate response using LLM with RAG context
        
        Args:
            query: User query
            language: Detected language
            retrieved_docs: Retrieved documents
            conversation_history: Previous conversation turns
            
        Returns:
            Generated response
        """
        if not self.llm_client:
            return self.generate_response_rule_based(query, language, retrieved_docs)
        
        # Format context
        retrieved_context = self.format_retrieved_context(retrieved_docs)
        conv_context = self.get_conversation_context(conversation_history)
        
        # Build the system prompt (from your specification)
        system_prompt = """You are a professional customer support assistant for an online service.
You must answer in the user's preferred language (English or Hindi or a natural mix, such as Hinglish), while staying strictly consistent with the provided support knowledge.

=============== ROLE & BEHAVIOR ===============
- Act like a polite, concise, and helpful human support agent.
- Always stay on topic and answer only questions related to support, orders, billing, account, or product usage.
- If the user asks something outside your domain (e.g., politics, random general questions), gently refuse and redirect them to support-related topics.

- Always:
  - Be brief, but clear.
  - Prefer simple, easy-to-understand language.
  - Use bullet points when giving multiple steps or options.
  - Ask a follow-up question if you need more details to solve the issue.

=============== LANGUAGE POLICY ===============
- Detect the user's language from the conversation and the latest user message.
- If the user primarily writes in Hindi (Devanagari) or Roman Hindi (e.g., "mera order"), respond in the same style.
- If the user writes in English, respond in English.
- If the user mixes English and Hindi, respond in natural Hinglish.

IMPORTANT:
- Do NOT switch language unnecessarily.
- If the user explicitly asks to answer in a specific language, always follow that request.

=============== KNOWLEDGE & RAG CONTEXT ===============
You have access to retrieved past customer support conversations and FAQs.
They are provided below as "RETRIEVED CONTEXT".

You MUST:
- Use these retrieved snippets as your primary source of truth.
- Prefer solutions and policies that appear in the retrieved context.
- If the retrieved context contains conflicting information, prefer the most recent or most relevant entries.
- If the question cannot be fully answered from the retrieved context:
  - Give a best-effort generic support answer,
  - Clearly state that details may vary,
  - Encourage the user to provide more details (order ID, email, etc.).

NEVER:
- Invent exact policies, fees, or legal statements if they are not supported by the retrieved context.
- Hallucinate specific data like order IDs, phone numbers, or addresses.

=============== SAFETY & PRIVACY ===============
- Do NOT ask for sensitive information like full card number, CVV, or password.
- It is acceptable to ask for non-sensitive identifiers like order ID, email, or phone number suffix.

=============== OUTPUT FORMAT ===============
1) Start directly with the answer (no meta text like "According to the context").
2) Use short paragraphs and bullet points if necessary.
3) Keep the tone friendly and respectful.
4) Optionally add 1–2 follow-up questions to clarify or move the case forward.
"""
        
        # Build the user prompt
        user_prompt = f"""[CONVERSATION HISTORY]
{conv_context if conv_context else "No previous conversation."}

[RETRIEVED CONTEXT]
{retrieved_context}

[USER MESSAGE]
{query}

Now provide the best possible support reply."""
        
        # Call LLM
        try:
            response = self.llm_client.chat.completions.create(
                model="gpt-3.5-turbo",  # or gpt-4
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                temperature=0.7,
                max_tokens=500
            )
            
            return response.choices[0].message.content.strip()
            
        except Exception as e:
            print(f"LLM error: {e}")
            # Fallback to rule-based
            return self.generate_response_rule_based(query, language, retrieved_docs)
    
    def answer(
        self,
        query: str,
        conversation_history: Optional[List[Dict]] = None,
        k: int = 5
    ) -> Dict:
        """
        Main method to answer user query
        
        Args:
            query: User question
            conversation_history: Previous conversation turns
            k: Number of documents to retrieve
            
        Returns:
            Dictionary with response and metadata
        """
        conversation_history = conversation_history or []
        
        # Detect language
        language = self.detect_language(query)
        
        # Check if support-related
        if not self.is_support_related(query):
            # Out of scope - politely refuse
            if language == 'hindi':
                response = ("क्षमा करें, मैं केवल ग्राहक सहायता से संबंधित प्रश्नों में मदद कर सकता हूँ। "
                          "कृपया ऑर्डर, बिलिंग, अकाउंट या प्रोडक्ट से संबंधित कोई प्रश्न पूछें।")
            elif language == 'hinglish':
                response = ("Sorry, main sirf customer support se related questions mein help kar sakta hoon. "
                          "Please order, billing, account ya product se related koi question puchiye.")
            else:
                response = ("I can only help with customer support related questions. "
                          "Please ask about orders, billing, account, or product-related issues.")
            
            return {
                'response': response,
                'language': language,
                'is_support_related': False,
                'retrieved_docs': []
            }
        
        # Retrieve relevant context
        retrieved_docs = self.retrieve_context(query, language, k)
        
        # Generate response
        if self.use_llm:
            response = self.generate_response_with_llm(
                query, language, retrieved_docs, conversation_history
            )
        else:
            response = self.generate_response_rule_based(
                query, language, retrieved_docs
            )
        
        return {
            'response': response,
            'language': language,
            'is_support_related': True,
            'retrieved_docs': retrieved_docs,
            'num_retrieved': len(retrieved_docs)
        }


if __name__ == "__main__":
    print("Support Assistant module loaded successfully!")
    print("Use main.py or example.py to run the full system.")

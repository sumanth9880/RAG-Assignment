"""
Answer Generator Module

Generates answers using OpenAI GPT with retrieved context.
"""

import os
import logging
from typing import List, Dict, Any
from openai import OpenAI

logger = logging.getLogger(__name__)


class AnswerGenerator:
    """
    Generates answers using OpenAI GPT with RAG context.
    """
    
    def __init__(self, model: str = "gpt-4"):
        """
        Initialize the answer generator.
        
        Args:
            model: OpenAI model name (gpt-4, gpt-3.5-turbo, etc.)
        """
        self.model = model
        api_key = os.getenv("OPENAI_API_KEY")
        
        if not api_key:
            raise ValueError("OPENAI_API_KEY not found in environment variables")
        
        # Initialize OpenAI client (v1.0+ syntax)
        self.client = OpenAI(api_key=api_key)
        
        logger.info(f"AnswerGenerator initialized with model: {model}")
    
    def generate(
        self,
        question: str,
        context_chunks: List[Dict[str, Any]],
        max_tokens: int = 500,
        temperature: float = 0.7
    ) -> str:
        """
        Generate an answer using retrieved context.
        
        Args:
            question: User's question
            context_chunks: List of retrieved context chunks with metadata
            max_tokens: Maximum tokens in response
            temperature: Sampling temperature (0-1)
            
        Returns:
            Generated answer as string
        """
        try:
            # Build context from chunks
            context = self._build_context(context_chunks)
            
            # Create prompt
            prompt = self._create_prompt(question, context)
            
            logger.info(f"Generating answer for question: {question[:50]}...")
            
            # Call OpenAI API (v1.0+ syntax)
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {
                        "role": "system",
                        "content": "You are a helpful assistant that answers questions based on the provided context. "
                                   "Only use information from the context. If the answer is not in the context, "
                                   "say 'I don't have enough information to answer that question.'"
                    },
                    {
                        "role": "user",
                        "content": prompt
                    }
                ],
                max_tokens=max_tokens,
                temperature=temperature
            )
            
            # Extract answer from response (v1.0+ syntax)
            answer = response.choices[0].message.content.strip()
            
            logger.info("Answer generated successfully")
            return answer
            
        except Exception as e:
            logger.error(f"Error generating answer: {e}")
            raise
    
    def _build_context(self, context_chunks: List[Dict[str, Any]]) -> str:
        """
        Build context string from retrieved chunks.
        
        Args:
            context_chunks: List of chunks with text and metadata
            
        Returns:
            Formatted context string
        """
        if not context_chunks:
            return "No relevant context found."
        
        context_parts = []
        for i, chunk in enumerate(context_chunks, 1):
            text = chunk.get('text', '')
            url = chunk.get('url', 'Unknown')
            title = chunk.get('title', 'Unknown')
            
            context_parts.append(
                f"[Source {i}] (from {title} - {url})\n{text}\n"
            )
        
        return "\n".join(context_parts)
    
    def _create_prompt(self, question: str, context: str) -> str:
        """
        Create the prompt for the LLM.
        
        Args:
            question: User's question
            context: Retrieved context
            
        Returns:
            Formatted prompt
        """
        prompt = f"""Context information:
{context}

Question: {question}

Please answer the question based only on the context provided above. 
If the context doesn't contain enough information, say so clearly.
Include relevant details and be specific."""
        
        return prompt


def main():
    """Test the answer generator."""
    
    # Load environment variables
    from dotenv import load_dotenv
    load_dotenv()
    
    # Configure logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    # Test data
    test_chunks = [
        {
            'text': 'Python is a high-level, interpreted programming language known for its simplicity.',
            'url': 'https://example.com/python',
            'title': 'Python Introduction'
        },
        {
            'text': 'Python supports multiple programming paradigms including procedural, object-oriented, and functional.',
            'url': 'https://example.com/python-features',
            'title': 'Python Features'
        }
    ]
    
    test_question = "What is Python?"
    
    try:
        # Initialize generator
        generator = AnswerGenerator(model="gpt-3.5-turbo")
        
        # Generate answer
        answer = generator.generate(test_question, test_chunks)
        
        print(f"\nQuestion: {test_question}")
        print(f"\nAnswer: {answer}")
        
    except Exception as e:
        logger.error(f"Test failed: {e}")


if __name__ == "__main__":
    main()

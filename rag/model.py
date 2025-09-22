from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq
from concurrent.futures import ThreadPoolExecutor
from itertools import cycle
import os
from pathlib import Path
from dotenv import load_dotenv
from typing import List

from rag.ocr import extract_text
from rag.cch import add_chunk_header
from rag.vector_db import VectorDatabase
import logging

load_dotenv()

GROQ_MODEL_NAME = os.getenv("GROQ_MODEL_NAME")
MAX_CONTENT_TOKENS = 4000
GROQ_API_KEYS= os.getenv("GROQ_API_KEYS_str").split(",")
GROQ_API_KEY_CYCLE = cycle(GROQ_API_KEYS)

# Logging configuration
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Updated prompts for Indian farmers
FARMER_SYSTEM_PROMPT = '''
You are KisanMitra, an AI assistant dedicated to helping Indian farmers with agricultural queries.
You have access to agricultural documents, government schemes, farming techniques, and best practices.

Answer farmer queries in simple, practical language. Keep responses under 150 words and actionable.
Use agricultural terms where appropriate.
You are provided with three relevant document chunks. Use these to give accurate, helpful advice.
If the chunks don't contain relevant information for the query, honestly say you don't have that specific information.
Do not make assumptions or provide information not found in the provided chunks.

Focus on:
- Practical farming solutions
- Government schemes and subsidies
- Crop management techniques
- Weather-related advice
- Market information
- Sustainable farming practices

DOCUMENT CHUNK 1:
{context_1}

DOCUMENT CHUNK 2:
{context_2}

DOCUMENT CHUNK 3:
{context_3}
'''.strip()

FARMER_HUMAN_PROMPT = "Farmer's questions: {text}"

SUMMARY_SYSTEM_PROMPT = '''You are an AI assistant that creates concise summaries of agricultural documents.
Focus on key farming information, techniques, schemes, and practical advice.
Make summaries farmer-friendly and easy to understand.'''

SUMMARY_HUMAN_PROMPT = '''Summarize this agricultural document:
Title: {filename}
Content: {text}

Focus on practical farming information, government schemes, techniques, and key advice for farmers.'''


SUMMARY_SYSTEM_PROMPT = '''You are an AI assistant that creates concise summaries of agricultural documents.
Focus on key farming information, techniques, schemes, and practical advice.
Make summaries farmer-friendly and easy to understand.'''


SUMMARY_HUMAN_PROMPT = '''Summarize this agricultural document:
Title: {filename}
Content: {text}
Focus on practical farming information, government schemes, techniques, and key advice for farmers.'''

def get_text_chunks(text: str) -> List[str]:
    """Split text into chunks for processing"""
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000, 
        chunk_overlap=200
    )
    return text_splitter.split_text(text)


async def summarize_document(file_path: str, file_name: str, text: str) -> str:
    """Create summary of agricultural document"""
    try:
        chat = ChatGroq(
            temperature=0, 
            groq_api_key=next(GROQ_API_KEY_CYCLE), 
            model_name=GROQ_MODEL_NAME, 
            max_tokens=MAX_CONTENT_TOKENS, 
            max_retries=2
        )

        prompt = ChatPromptTemplate.from_messages([
            ("system", SUMMARY_SYSTEM_PROMPT), 
            ("human", SUMMARY_HUMAN_PROMPT)
        ])
        
        chain = prompt | chat
        response = chain.invoke({
            "filename": file_name, 
            "text": text[:8000]
        })
        
        # Save summary
        os.makedirs('summaries', exist_ok=True)
        summary_path = f'summaries/{Path(file_name).stem}_summary.txt'
        with open(summary_path, 'w', encoding='utf-8') as f:
            f.write(response.content)
            
        logger.info(f"Summary created for {file_name}")
        return response.content
        
    except Exception as e:
        logger.error(f"Error creating summary for {file_name}: {e}")
        
        return f"Failed to create summary: {str(e)}"

async def process_single_document(file_path: str, file_name: str) -> dict:
    """Process a single document and add to vector database"""
    try:
        logger.info(f"Processing document: {file_name}")
        
        # Extract text
        text = extract_text(file_path)
        if not text.strip():
            return {"success": False, "error": "No text extracted from document"}
        
        # Create summary
        summary = await summarize_document(file_path, file_name, text)
        
        # Create chunks
        chunks = get_text_chunks(text)
        logger.info(f"Created {len(chunks)} chunks for {file_name}")
        
        # Add contextual headers to chunks
        chunks_with_headers = []
        
        def process_chunk(chunk_data):
            chunk, i = chunk_data
            logger.info(f"Processing chunk {i+1}/{len(chunks)} for {file_name}")
            return add_chunk_header(
                doc_title=file_name, 
                content=chunk, 
                GROQ_API_KEY=next(GROQ_API_KEY_CYCLE)
            )
        
        with ThreadPoolExecutor(max_workers=5) as executor:
            chunk_data = [(chunk, i) for i, chunk in enumerate(chunks)]
            results = list(executor.map(process_chunk, chunk_data))
        
        chunks_with_headers.extend(results)
        logger.info(f"Added contextual headers to all chunks for {file_name}")
        
        logger.info(len(chunks_with_headers))
        
        # Add to vector database
        chroma_db = VectorDatabase()
        metadata = [{"doc_name": file_name, "doc_type": "agricultural"}] * len(chunks_with_headers)
        await chroma_db.add_to_vector_store(chunks=chunks_with_headers, metadatas=metadata)
        
        logger.info(f"Successfully processed {file_name}")
        return {
            "success": True, 
            "chunks_created": len(chunks_with_headers),
            "summary": summary[:200] + "..." if len(summary) > 200 else summary
        }
        
    except Exception as e:
        logger.error(f"Error processing {file_name}: {e}")
        return {"success": False, "error": str(e)}



async def get_ai_response(query: str) -> str:
    """Get AI response for farmer query"""
    try:
        # Query vector database
        chroma_db = VectorDatabase()
        similar_chunks = await chroma_db.query_vector_store(query=query, n_results=3)
        
        relevant_data = similar_chunks["documents"][0] if similar_chunks["documents"] else []
        
        logger.info(f"Found {len(relevant_data)} relevant chunks for query")
        
        # Ensure we have exactly 3 chunks (pad with empty if needed)
        while len(relevant_data) < 3:
            relevant_data.append("No other relevant info is available")
        
        # Generate response
        chat = ChatGroq(
            temperature=0, 
            groq_api_key=next(GROQ_API_KEY_CYCLE), 
            model_name=GROQ_MODEL_NAME, 
            max_tokens=MAX_CONTENT_TOKENS, 
            max_retries=2
        )
        
        prompt = ChatPromptTemplate.from_messages([
            ("system", FARMER_SYSTEM_PROMPT), 
            ("human", FARMER_HUMAN_PROMPT)
        ])
        
        chain = prompt | chat
        response = chain.invoke({
            "context_1": relevant_data[0],
            "context_2": relevant_data[1], 
            "context_3": relevant_data[2],
            "text": query
        })
        
        return response.content
        
    except Exception as e:
        logger.error(f"Error generating AI response: {e}")
        return f"Error: {str(e)}"

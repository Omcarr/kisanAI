from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq
import os
from dotenv import load_dotenv

load_dotenv()

HUGGINGFACE_TOKEN = os.getenv("HUGGINGFACE_TOKEN")
MAX_CONTENT_TOKENS = 4000
TOKENIZER_MODEL_NAME = os.getenv("TOKENIZER_MODEL_NAME")
GROQ_MODEL_NAME = os.getenv("GROQ_MODEL_NAME")

SYSTEM = '''
You are creating contextual headers for agricultural document chunks to help Indian farmers.
The document is titled: {doc_title}

Create a descriptive title and brief summary for this chunk that will help in:
- Finding relevant farming information quickly
- Understanding agricultural techniques and practices
- Locating government schemes and subsidies
- Identifying crop-specific guidance
- Finding seasonal farming advice

Your response should be a clear title followed by a concise summary (under 15 words) that captures:
- Main agricultural topic (crops, techniques, schemes, etc.)
- Target farming context (season, region, crop type if mentioned)
- Key actionable information

Format: "Title: [Clear agricultural title] | Summary: [Brief farming-focused summary]"

Example good responses:
- "Title: Wheat Sowing Techniques for Rabi Season | Summary: Best practices for wheat planting timing and seed treatment methods"
- "Title: PM-KISAN Scheme Benefits and Application | Summary: Government subsidy details and application process for farmers"
- "Title: Organic Fertilizer Preparation Methods | Summary: Steps to create natural fertilizers using farm waste materials"

Your response MUST ONLY contain the title and summary in the specified format. Nothing else.
'''.strip()

TRUNCATION_MESSAGE = "Note: This text represents part of a larger agricultural document. Your header should reflect the specific content of this chunk while being useful for farming information retrieval."

HUMAN = "{text}"

def add_chunk_header(doc_title: str, content: str, GROQ_API_KEY: str):
    """
    Add contextual header to document chunk for better agricultural information retrieval
    
    Args:
        doc_title: Name of the agricultural document
        content: Text content of the chunk
        GROQ_API_KEY: API key for Groq service
    
    Returns:
        str: Header + original content combined
    """
    try:
        chat = ChatGroq(
            temperature=0, 
            groq_api_key=GROQ_API_KEY, 
            model_name=GROQ_MODEL_NAME, 
            max_tokens=MAX_CONTENT_TOKENS, 
            max_retries=2
        )
        
        prompt = ChatPromptTemplate.from_messages([
            ("system", SYSTEM), 
            ("human", HUMAN)
        ])
        
        chain = prompt | chat
        response = chain.invoke({
            "doc_title": doc_title, 
            "text": content[:2000]  # Limit content to prevent token overflow
        })
        
        # Extract the header and combine with content
        header = response.content.strip()
        
        # Add separator and combine with original content
        enhanced_chunk = f"{header}\n\n{'='*50}\n\n{content}"
        
        return enhanced_chunk
        
    except Exception as e:
        # Fallback: return content with basic header if API call fails
        print(f"Error creating chunk header: {e}")
        fallback_header = f"Title: Agricultural Information from {doc_title} | Summary: Farming guidance and agricultural information"
        return f"{fallback_header}\n\n{'='*50}\n\n{content}"

def create_agricultural_metadata(doc_title: str, content: str) -> dict:
    """
    Create metadata for agricultural documents to improve searchability
    
    Args:
        doc_title: Name of the document
        content: Text content to analyze
    
    Returns:
        dict: Metadata dictionary with agricultural tags
    """
    metadata = {
        "doc_name": doc_title,
        "doc_type": "agricultural",
        "content_length": len(content),
    }
    
    # Simple keyword-based categorization
    content_lower = content.lower()
    
    # Crop types
    crops = ["wheat", "rice", "corn", "cotton", "sugarcane", "potato", "onion", "tomato", 
             "soybean", "groundnut", "mustard", "barley", "bajra", "jowar"]
    found_crops = [crop for crop in crops if crop in content_lower]
    if found_crops:
        metadata["crops"] = found_crops
    
    # Agricultural practices
    practices = ["irrigation", "fertilizer", "pesticide", "harvesting", "sowing", "planting", 
                "organic", "sustainable", "crop rotation", "soil management"]
    found_practices = [practice for practice in practices if practice in content_lower]
    if found_practices:
        metadata["practices"] = found_practices
    
    # Seasons
    seasons = ["rabi", "kharif", "zaid", "summer", "winter", "monsoon"]
    found_seasons = [season for season in seasons if season in content_lower]
    if found_seasons:
        metadata["seasons"] = found_seasons
    
    # Government schemes (common Indian agricultural schemes)
    schemes = ["pm-kisan", "fasal bima", "soil health card", "pradhan mantri", 
              "subsidy", "loan", "credit", "msp", "minimum support price"]
    found_schemes = [scheme for scheme in schemes if scheme in content_lower]
    if found_schemes:
        metadata["schemes"] = found_schemes
    
    return metadata
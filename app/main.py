import asyncio
import os
import tempfile
from pathlib import Path
from typing import List, Optional
from fastapi import FastAPI, File, UploadFile, WebSocket, WebSocketDisconnect, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import uvicorn
import json
import logging

from ws.websocket import ConnectionManager
from models.pydantic_models import ChatMessage, DocumentProcessResponse
from rag.model import process_single_document, get_ai_response
from rag.vector_db import VectorDatabase
from dotenv import load_dotenv

load_dotenv()

# Logging configuration
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)
manager = ConnectionManager()

app = FastAPI()

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
async def root():
    return {"message": "KisanMitra RAG API - Helping Indian Farmers with AI"}

@app.get("/health")
async def health_check():
    return {"status": "healthy", "service": "KisanMitra RAG API"}

@app.post("/upload-documents", response_model=DocumentProcessResponse)
async def upload_documents(files: List[UploadFile] = File(...)):
    """Bulk upload and process agricultural documents"""
    processed_files = []
    failed_files = []
    
    if not files:
        raise HTTPException(status_code=400, detail="No files provided")
    
    logger.info(f"Processing {len(files)} files")
    
    for file in files:
        temp_path = None
        try:
            # Validate file type
            if not file.filename.lower().endswith(('.pdf', '.png', '.jpg', '.jpeg')):
                failed_files.append({
                    "filename": file.filename,
                    "error": "Unsupported file type. Only PDF and image files are supported."
                })
                continue
            
            # Save uploaded file temporarily
            with tempfile.NamedTemporaryFile(delete=False, suffix=Path(file.filename).suffix) as temp_file:
                content = await file.read()
                temp_file.write(content)
                temp_path = temp_file.name
            
            # Process document
            logger.info("porcsssing started")
            result = await process_single_document(temp_path, file.filename)
            logger.info("processes")
            
            if result["success"]:
                processed_files.append({
                    "filename": file.filename,
                    "chunks_created": result["chunks_created"],
                    "summary": result["summary"]
                })
            else:
                failed_files.append({
                    "filename": file.filename,
                    "error": result["error"]
                })
                
        except Exception as e:
            logger.error(f"Error processing file {file.filename}: {e}")
            failed_files.append({
                "filename": file.filename,
                "error": str(e)
            })
        finally:
            # Clean up temporary file
            if temp_path and os.path.exists(temp_path):
                os.unlink(temp_path)
    
    return DocumentProcessResponse(
        success=len(processed_files) > 0,
        message=f"Processed {len(processed_files)} files successfully, {len(failed_files)} failed",
        processed_files=[f["filename"] for f in processed_files],
        failed_files=[f["filename"] for f in failed_files]
    )

@app.post("/chat")
async def chat_endpoint(message: ChatMessage):
    """REST endpoint for chat queries"""
    try:
        response = await get_ai_response(message.message)
        return {
            "success": True,
            "query": message.message,
            "response": response,
            "user_id": message.user_id
        }
    except Exception as e:
        logger.error(f"Error in chat endpoint: {e}")
        raise HTTPException(status_code=500, detail=f"Internal server error: {str(e)}")
    

@app.websocket("/ws/chat")
async def websocket_chat_endpoint(websocket: WebSocket):
    """WebSocket endpoint for real-time chat with KisanMitra"""
    await manager.connect(websocket)
    
    # Send welcome message
    welcome_message = {
        "type": "system",
        "message": "नमस्ते! मैं किसानमित्र हूं। मैं आपकी खेती संबंधी समस्याओं में मदद कर सकता हूं। कोई भी सवाल पूछिए।",
        "timestamp": asyncio.get_event_loop().time()
    }
    await manager.send_personal_message(json.dumps(welcome_message), websocket)
    
    try:
        while True:
            # Receive message from client
            data = await websocket.receive_text()
            
            try:
                message_data = json.loads(data)
                user_query = message_data.get("message", "").strip()
                user_id = message_data.get("user_id", "anonymous")
                
                if not user_query:
                    error_response = {
                        "type": "error",
                        "message": "कृपया कोई सवाल भेजिए।",
                        "timestamp": asyncio.get_event_loop().time()
                    }
                    await manager.send_personal_message(json.dumps(error_response), websocket)
                    continue
                
                logger.info(f"Received query from {user_id}: {user_query}")
                
                # Send typing indicator
                typing_response = {
                    "type": "typing",
                    "message": "जवाब तैयार कर रहा हूं...",
                    "timestamp": asyncio.get_event_loop().time()
                }
                await manager.send_personal_message(json.dumps(typing_response), websocket)
                
                # Get AI response
                ai_response = await get_ai_response(user_query)
                
                # Send AI response
                response_data = {
                    "type": "response",
                    "query": user_query,
                    "message": ai_response,
                    "user_id": user_id,
                    "timestamp": asyncio.get_event_loop().time()
                }
                await manager.send_personal_message(json.dumps(response_data), websocket)
                
                logger.info(f"Sent response to {user_id}")
                
            except json.JSONDecodeError:
                error_response = {
                    "type": "error",
                    "message": "गलत संदेश प्रारूप। कृपया सही JSON भेजिए।",
                    "timestamp": asyncio.get_event_loop().time()
                }
                await manager.send_personal_message(json.dumps(error_response), websocket)
                
            except Exception as e:
                logger.error(f"Error processing message: {e}")
                error_response = {
                    "type": "error",
                    "message": f"तकनीकी समस्या हुई है। कृपया दोबारा कोशिश करें। Error: {str(e)}",
                    "timestamp": asyncio.get_event_loop().time()
                }
                await manager.send_personal_message(json.dumps(error_response), websocket)
                
    except WebSocketDisconnect:
        manager.disconnect(websocket)
        logger.info("WebSocket disconnected")
    except Exception as e:
        logger.error(f"WebSocket error: {e}")
        manager.disconnect(websocket)
        
        
@app.get("/stats")
async def get_stats():
    """Get system statistics"""
    try:
        chroma_db = VectorDatabase()
        # This is a basic stats endpoint - you might want to add more detailed stats
        return {
            "service": "KisanMitra RAG API",
            "active_websocket_connections": len(manager.active_connections),
            "status": "operational"
        }
    except Exception as e:
        logger.error(f"Error getting stats: {e}")
        return {"error": str(e)}


if __name__ == "__main__":
    # Create necessary directories
    os.makedirs('summaries', exist_ok=True)
    
    # Run the application
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8080,
        reload=True,
        log_level="info"
    )
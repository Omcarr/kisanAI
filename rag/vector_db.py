import chromadb
from chromadb.utils import embedding_functions
from chromadb.config import Settings
from dotenv import load_dotenv
import logging

load_dotenv()

# Logging configuration
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

PERSIST_DIRECTORY = "test_db"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

class VectorDatabase:
    def __init__(self) -> None:
        self.chroma_client = None
        self.collection = None
    

    async def connect(self) -> None:
        self.chroma_client = await chromadb.AsyncHttpClient(
                    settings=Settings(chroma_api_impl="rest",
                            chroma_server_host="localhost",
                            chroma_server_http_port=8000)
                    )
        
        self.collection = await self.chroma_client.get_or_create_collection(name="prod")
        
    async def add_to_vector_store(self, chunks: list, metadatas: list=[]) -> None:
        if not self.chroma_client:
            await self.connect()
        
        with open("embedding_id.txt", "r") as f:
            last_used_id = int(f.readline())
        
        with open("embedding_id.txt", "w") as f:
            f.write(str(last_used_id+len(chunks)))


        ids = list(range(last_used_id, last_used_id+len(chunks)))
        ids = list(map(str, ids))

        if not metadatas:
            metadatas = [{"test":True}]*len(chunks)

        await self.collection.add(documents=chunks, metadatas=metadatas, ids=ids)


    async def query_vector_store(self, query: str, metadata=None, n_results=3) -> list:
        if not self.chroma_client:
            await self.connect()

        result = await self.collection.query(query_texts=[query], where=metadata, n_results=n_results)
        
        return result
    
    async def delete_from_vector_store(self, doc_name: str, ids: list) -> None:
        if not self.chroma_client:
            await self.connect()


        if doc_name:
            await self.collection.delete(where={"doc_name": doc_name})
        
        elif ids:
            await self.collection.delete(ids=ids)
        

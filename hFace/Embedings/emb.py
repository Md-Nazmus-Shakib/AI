from langchain_huggingface import HuggingFaceEmbeddings,HuggingFaceEndpoint
from dotenv import load_dotenv
load_dotenv()

# llm = HuggingFaceEndpoint(
#     repo_id="sentence-transformers/all-MiniLM-L6-v2",
#     task="text-embedding"  # Changed to text-embedding for embeddings
# )
embeddings = HuggingFaceEmbeddings(model_name = "sentence-transformers/all-MiniLM-L6-v2")

documents=[
    "Dhaka is the capital of Bangladesh",
    "Chittagong is the trade-capital of Bangladesh"
    "Netrokona is the hour-capital of Banglaesh"
    
    ]
#text="Dhaka is the capital of Bangladesh"
#vector = embeddings.embed_query(text)
vector = embeddings.embed_documents(documents)

print(str(vector))
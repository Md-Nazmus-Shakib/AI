from langchain_huggingface import HuggingFaceEmbeddings
from dotenv import load_dotenv  
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

load_dotenv()

embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

documents=[
    "Dhaka is the capital of Bangladesh",
    "Chittagong is the trade-capital of Bangladesh",
    "Netrokona is the hour-capital of Bangladesh",
    "Mymenshing  is the education-capital of Bangladesh"
]
query = "Tell me about ashulia"

doc_embeddings = embeddings.embed_documents(documents)
query_embedding = embeddings.embed_query(query)

scores = cosine_similarity([query_embedding], doc_embeddings)[0]
index,score=sorted(list(enumerate(scores)),key=lambda x:x[1])[-1]

print(query)

threshold = 0.5
if score > threshold:
    print(documents[index])
    print("Similarity Score :",score)
else:
    print("Query is not similar to any document.")
    print("Similarity Score :",score)





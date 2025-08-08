from langchain_groq import ChatGroq
from dotenv import load_dotenv

load_dotenv()

# llm = ChatGroq(model="llama-3.3-70b-versatile")
# result = llm.invoke("Tell me something about Excel Technologies Bangladesh")

model = ChatGroq(model="llama-3.3-70b-versatile",temperature=1.5, max_tokens=100)
result = model.invoke("Tell me something about Excel Technologies Bangladesh")
print(result.content)


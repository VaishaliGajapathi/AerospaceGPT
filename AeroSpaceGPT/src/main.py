import os
from dotenv import load_dotenv
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from groq import Groq

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
VECTORSTORE_PATH = "./data/faiss_index"

# Embedding model
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

print("📂 Loading FAISS Vectorstore...")
vectorstore = FAISS.load_local(VECTORSTORE_PATH, embeddings, allow_dangerous_deserialization=True)

# Groq client
client = Groq(api_key=GROQ_API_KEY)

def ask_groq(prompt):
    res = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[{"role": "user", "content": prompt}],
        temperature=0
    )
    return res.choices[0].message.content

def main():
    print("\n🚀 AeroSpaceGPT (Groq + RAG)")
    print("Type 'exit' to quit.\n")

    while True:
        q = input("🔍 Ask: ")

        if q.lower() in ("exit", "quit"):
            print("\n👋 Goodbye!\n")
            break

        results = vectorstore.similarity_search(q, k=3)
        context = "\n".join([doc.page_content for doc in results])

        prompt = f"""
Use ONLY the context below to answer factually.

Context:
{context}

Question: {q}
Answer:
"""

        print("\n🤖:", ask_groq(prompt), "\n")

if __name__ == "__main__":
    main()


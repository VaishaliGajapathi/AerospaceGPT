import os
import streamlit as st
from dotenv import load_dotenv
from groq import Groq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

load_dotenv()
os.environ["TOKENIZERS_PARALLELISM"] = "false"

# ---------------- PATH FIX ----------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VECTORSTORE_PATH = os.path.join(BASE_DIR, "vectorstore")

# Load embeddings
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

# Check vectorstore exists
faiss_index = os.path.join(VECTORSTORE_PATH, "index.faiss")
faiss_pkl = os.path.join(VECTORSTORE_PATH, "index.pkl")

if not os.path.exists(faiss_index) or not os.path.exists(faiss_pkl):
    st.error("❌ Vector database missing! Run:  `python src/create_vectorstore.py`")
    st.stop()

# Load Vector Database
vectorstore = FAISS.load_local(VECTORSTORE_PATH, embeddings, allow_dangerous_deserialization=True)

# Groq Client
client = Groq(api_key=os.getenv("GROQ_API_KEY"))

def get_answer(question):
    docs = vectorstore.similarity_search(question, k=3)
    context = "\n\n".join([d.page_content for d in docs])

    prompt = f"""
    You are AeroSpaceGPT specialized in aerospace research. 
    Use ONLY the provided context to answer.
    If not found, say: "Not found in knowledge base."

    Context:
    {context}

    Question: {question}
    """

    resp = client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[{"role": "user", "content": prompt}],
        temperature=0
    )

    return resp.choices[0].message.content


# ---------------- UI ----------------
st.set_page_config(page_title="AeroSpaceGPT", page_icon="🚀")
st.title("🚀 AeroSpaceGPT - Research Chatbot")

query = st.text_input("Ask a question:")

if st.button("Send"):
    if query.strip():
        st.write("### 🤖 Answer:")
        st.write(get_answer(query))

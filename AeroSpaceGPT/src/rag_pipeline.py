from langchain.chains import RetrievalQA
from langchain_openai import ChatOpenAI
from langchain_community.vectorstores import FAISS
from app.config import OPENAI_API_KEY, EMBEDDING_MODEL, LLM_MODEL

def load_vectorstore(path="vectorstore_index"):
    return FAISS.load_local(path, OpenAIEmbeddings(), allow_dangerous_deserialization=True)

def create_rag_chain(vectorstore):
    llm = ChatOpenAI(model="gpt-4o-mini")
    return RetrievalQA.from_chain_type(llm=llm, retriever=vectorstore.as_retriever(), return_source_documents=True)

print("API Key Loaded:", OPENAI_API_KEY is not None)
print("Embedding Model:", EMBEDDING_MODEL)

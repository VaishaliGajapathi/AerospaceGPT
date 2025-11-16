import os
from langchain_community.document_loaders import PyPDFLoader, UnstructuredWordDocumentLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

DOCS_PATH = "data/docs"
VECTORSTORE_PATH = "data/faiss_index"

def load_all_documents():
    documents = []

    for filename in os.listdir(DOCS_PATH):
        filepath = os.path.join(DOCS_PATH, filename)

        if filename.lower().endswith(".pdf"):
            print(f"📄 Loading PDF: {filename}")
            loader = PyPDFLoader(filepath)
            documents.extend(loader.load())

        elif filename.lower().endswith(".docx"):
            print(f"📄 Loading DOCX: {filename}")
            loader = UnstructuredWordDocumentLoader(filepath)
            documents.extend(loader.load())

        else:
            print(f"⚠️ Skipping unsupported file: {filename}")

    return documents

def main():
    print("📥 Loading documents...")
    documents = load_all_documents()
    print(f"📄 Total documents loaded: {len(documents)}")

    if len(documents) == 0:
        print("❌ No valid documents found. Please add PDF or DOCX files.")
        return

    print("✂️ Splitting documents...")
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = splitter.split_documents(documents)
    print(f"🧩 Total chunks created: {len(chunks)}")

    print("🧠 Creating embeddings...")
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

    print("💾 Saving FAISS vectorstore...")
    vectorstore = FAISS.from_documents(chunks, embeddings)
    vectorstore.save_local(VECTORSTORE_PATH)

    print("🎉 Vectorstore Created Successfully!")

if __name__ == "__main__":
    main()

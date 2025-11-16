from langchain.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
import os, glob

def load_documents(data_path="data/"):
    docs = []
    for file in glob.glob(os.path.join(data_path, "*.pdf")):
        loader = PyPDFLoader(file)
        docs.extend(loader.load())
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
    return splitter.split_documents(docs)

AeroSpaceGPT

AeroSpaceGPT is an open-source research and analysis framework designed for educational and scientific exploration in space science, planetary data, and aerospace research. The goal of this project is to help students, researchers, and developers interact with NASA-based datasets using large language model reasoning, vector search, and retrieval-augmented generation (RAG). It supports research in planetary science, astronomy, satellite systems, space mission data, and aerospace engineering concepts.

Project Structure
AeroSpaceGPT/
├── data/                      # NASA and external datasets
│   ├── nasa_docs/             # Raw research files (PDF, text, etc.)
│   └── processed/             # Cleaned, extracted, or OCR-converted files
├── models/                    # Embedding model and LLM settings
├── app/
│   ├── main.py                # Primary application entry point
│   └── rag_pipeline.py        # RAG workflow and querying logic
├── vectorstore/               # FAISS or Chroma vector database
├── requirements.txt
├── README.md
└── LICENSE

Key Features

Ability to ask research-based questions related to space science, planetary data, and aerospace topics

Retrieval-augmented generation (RAG) over NASA publications and related documents

Support for multiple scientific domains including astrophysics, planetary atmospheres, satellite systems, space exploration programs, and space weather

Compatible with OpenAI, Llama, and other LLM providers

Automated ingestion and preprocessing of research PDFs

Expandable design that allows new datasets and models to be added easily

Data Setup

All source documents should be placed in:

/data/nasa_docs/


Supported formats include PDF, TXT, CSV, JSON, and HTML.

Installation
git clone https://github.com/yourusername/AeroSpaceGPT.git
cd AeroSpaceGPT
pip install -r requirements.txt

Environment Setup

Create a .env file with the following variables:

OPENAI_API_KEY=your-api-key
EMBEDDING_MODEL=text-embedding-3-large
LLM_MODEL=gpt-4o-mini

Running the Application
python app/main.py


Example query:

Explain how Mars atmospheric density compares to Earth and how it affects landing systems.

Development Roadmap

Core RAG pipeline (completed)

NASA document ingestion (completed)

Web-based chat interface (in progress)

Satellite image-based machine learning module (planned)

Space mission timeline and reasoning agent (planned)

Contribution Guidelines

Fork the repository

Create a development branch

Make and commit changes

Submit a pull request

Licensing

This project is open for research and educational purposes. NASA dataset usage follows the NASA Open Data License.
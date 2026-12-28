
# RAG Document Assistant

An AI-powered document question-answering application built using Retrieval-Augmented Generation (RAG).

## About the Project

RAG Document Assistant allows users to upload documents and ask questions based on their content.

Instead of relying only on the language model's existing knowledge, the application retrieves relevant information from uploaded documents and uses it to generate context-aware answers.

## Key Features

- Upload and process documents.
- Extract and split document text into chunks.
- Generate embeddings for document content.
- Store and retrieve relevant information using a vector database.
- Ask natural-language questions about uploaded documents.
- Generate answers using a Retrieval-Augmented Generation pipeline.

## How It Works

1. User uploads a document.
2. The application extracts the text.
3. Text is divided into smaller chunks.
4. Embeddings are generated.
5. Relevant chunks are retrieved based on the user's question.
6. The language model generates an answer using the retrieved context.

## Technology Stack

- Python
- Streamlit
- Embedding Models
- Vector Database
- Large Language Models (LLMs)
- Retrieval-Augmented Generation (RAG)

## Installation

Clone the repository:

```bash
git clone https://github.com/SanchitBN/Rag-Document-Assistant.git
```

Navigate to the project folder:

```bash
cd Rag-Document-Assistant/rag-document-assistant
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the application:

```bash
streamlit run app.py
```

## Project Objective

To build an AI-powered assistant that makes information retrieval from documents faster, easier, and more interactive.

## Author

MCA Student | Data Analytics | AI & Machine Learning

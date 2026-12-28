# Intelligent Document Assistant (RAG)

A local Streamlit app for asking questions about PDF documents. It extracts
page-aware text, creates overlapping chunks, embeds them with a Sentence
Transformer, searches those vectors in FAISS, and asks a local Ollama model to
answer using the retrieved excerpts.

## Requirements

- Windows, macOS, or Linux
- Python 3.11 or 3.12
- Ollama and a locally downloaded chat model (only needed to generate answers)

No hosted or paid API is used by default. The Sentence Transformer model is
downloaded from Hugging Face on first use; subsequent runs can use the local
cache.

## Setup on Windows

From PowerShell, in the project directory:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Install Ollama, then download the default model:

```powershell
winget install --id Ollama.Ollama -e
ollama pull llama3.2
ollama list
```

If PowerShell says `ollama` is not recognized, open a new terminal after
installing Ollama. On some systems, Ollama runs in the background after
installation. You can check it by running `ollama list`.

Optional: copy `.env.example` to `.env` and change the default model or chunk
settings. Never put API keys in source code.

## Run

From the project directory, with `.venv` active:

```powershell
streamlit run app.py
```

Streamlit opens the app in your browser, usually at
`http://localhost:8501`. Upload PDFs, select **Process PDFs**, then ask a
question in the chat input. Use the sidebar button to clear both the document
index and conversation.

For a quick setup check:

```powershell
python -m pip check
python -m compileall app.py config.py src
```

## Architecture

- `app.py`: Streamlit UI, session conversation, document processing trigger.
- `config.py`: optional `.env`-based defaults.
- `src/document_processor.py`: PDF extraction and page-attributed chunking.
- `src/embeddings.py`: local `all-MiniLM-L6-v2` embedding model.
- `src/vector_store.py`: in-memory FAISS index and semantic retrieval.
- `src/rag_pipeline.py`: Ollama prompt and grounded answer generation.

## RAG workflow

1. PyPDF extracts text from each page and records the PDF filename and page.
2. The text splitter creates overlapping chunks, retaining page metadata.
3. Sentence Transformers creates normalized vectors for those chunks.
4. FAISS finds the most similar chunks for the user's question.
5. The retrieved excerpts are sent to Ollama with instructions to answer only
   from the supplied document text and to say when evidence is missing.
6. The app displays the generated answer separately from its retrieved source
   excerpts and page numbers.

The FAISS index and chat history live in Streamlit session state; they are not
persisted to disk. Scanned PDFs without an embedded text layer require OCR,
which is not included in this MVP.

## Sample questions

1. What is the document's main conclusion?
2. Which dates or deadlines are mentioned?
3. What steps does the document recommend?
4. Which people or organizations are named, and what roles do they have?
5. Does the document state a specific amount, and where?

## GitHub

Create a new empty repository on GitHub, then from the project directory:

```powershell
git init
git add .
git commit -m "Build local RAG document assistant"
git branch -M main
git remote add origin https://github.com/YOUR-USERNAME/YOUR-REPOSITORY.git
git push -u origin main
```

Do not commit `.env`, `.venv`, uploaded PDFs, or secrets.

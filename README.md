# streamlit_practice

Experiments with Streamlit and retrieval-augmented generation (RAG): answering questions about a CV and an "about me" text using ChromaDB for retrieval and Google Gemini for answers.

## What's inside

| File | What it does |
| --- | --- |
| `hello.py`, `widgets.py` | First Streamlit apps: text, charts and widgets |
| `create_chromadb.py` | Stores the lines of `about_me.txt` in a persistent ChromaDB collection and queries it |
| `embedd.py` | Gets text embeddings from Amazon Titan through AWS Bedrock |
| `rag_1.py` | Streamlit RAG demo: reads the PDF in `data/`, stores chunks in ChromaDB and answers with Gemini |
| `bedrock.py` | The same RAG demo using Bedrock Titan embeddings and Gemini for the answer |
| `complete_rag.py` | Full pipeline: Titan embeddings, ChromaDB retrieval of the top results, then `gemini-2.5-flash-lite` for the answer |
| `prompt_without_rag.py` | Sends the whole PDF to Gemini without retrieval, for comparison |
| `gemini_image_response.py` | Streamlit app that sends an image to Gemini |
| `response.py` | Tries Google's Agent Development Kit (ADK) with a Gemini agent |

The `chroma*` folders are saved ChromaDB databases from these experiments.

## Tech stack

Python, Streamlit, ChromaDB, Google Gemini (`google-genai`), AWS Bedrock (Titan embeddings) with boto3, PyPDF2, python-dotenv

## How to run

```bash
python -m venv venv
source venv/bin/activate
pip install streamlit chromadb google-genai google-generativeai boto3 PyPDF2 python-dotenv
```

Put `GOOGLE_API_KEY=<your key>` in a `.env` file. The Bedrock scripts also need AWS credentials with access to Titan embeddings. Then run one of the apps, for example:

```bash
streamlit run rag_1.py
```

## Status

Learning experiments with RAG and LLM APIs.

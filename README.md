# RAG Document Assistant

A small retrieval-augmented generation (RAG) example that loads a YouTube transcript, splits it into chunks, embeds the chunks, and answers questions using retrieved context. The examples use LangChain, Supadata, Hugging Face sentence-transformer embeddings, FAISS, and an OpenAI chat model.

## Setup

1. Create and activate a virtual environment.
2. Install dependencies with `pip install -r requirements.txt`.
3. Copy `.env.example` to `.env` and add your own API keys. Keep `.env` private.
4. Run either `python 1_main.py` or `python 2_with_cain.py`.

The scripts currently use a sample YouTube video ID in the source. Replace it with a video whose transcript you are allowed to access.

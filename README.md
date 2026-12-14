# TXON_02 — Text Keyword Search & Document Q&A

**TXON AI Engineer Internship • Week 02, Task 02**

A lightweight Retrieval-Augmented Generation (RAG) command-line application built in Python. It indexes a local folder of `.txt` documents, ranks paragraphs using a custom **TF-IDF and cosine similarity** retrieval engine, and answers user questions strictly from the matched context via an OpenAI-compatible LLM API.

## Architecture & Workflow

- **Document Ingestion (`load_documents`):** Reads all `.txt` files inside `documents/` and splits them into paragraph chunks tagged with source filenames.
- **Keyword Retrieval (`search_relevant_chunks`):** Tokenizes text, removes stop words, computes smooth TF-IDF vectors (`math`, `Counter`), and ranks chunks via cosine similarity.
- **Grounded Generation (`generate_grounded_answer`):** Sends only the top retrieved paragraphs to the LLM (`temperature=0.2`) with strict rules against using outside knowledge.
- **Interactive CLI (`main`):** Runs a continuous terminal Q&A loop displaying source filenames, similarity scores, and concise answers.

## Tech Stack

- **Language:** Python 3.10+
- **Information Retrieval:** Python Standard Library (`math`, `re`, `collections.Counter`)
- **LLM SDK:** `openai`
- **Environment Management:** `python-dotenv`

## Project Structure

- `documents/` — Sample `.txt` knowledge base (`company_policy.txt`, `product_specs.txt`, `txon_internship.txt`)
- `doc_qa.py` — Main TF-IDF retrieval and LLM Q&A script
- `.gitignore` — Excludes `.env`, `venv/`, and `__pycache__/`
- `README.md` — Project documentation

## Setup & Usage

1. Create and activate a virtual environment:
   - Windows: `python -m venv venv` then `.\venv\Scripts\Activate.ps1`
   - macOS/Linux: `python3 -m venv venv` then `source venv/bin/activate`
2. Install dependencies: `python -m pip install openai python-dotenv`
3. Create a `.env` file with `LLM_API_KEY`, `LLM_BASE_URL`, and `LLM_MODEL`.
4. Run the application: `python doc_qa.py`

## Author

**Osama Rahman** — AI Engineer Intern, TXON Internship Program

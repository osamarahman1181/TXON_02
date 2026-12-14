import math
import os
import re
from collections import Counter
from dotenv import load_dotenv
from openai import OpenAI

# 1. Load API credentials from .env
load_dotenv()

API_KEY = os.getenv("LLM_API_KEY")
BASE_URL = os.getenv("LLM_BASE_URL", "https://api.groq.com/openai/v1")
MODEL_NAME = os.getenv("LLM_MODEL", "openai/gpt-oss-120b")

if not API_KEY:
    raise ValueError("Missing LLM_API_KEY. Check your .env file.")

client = OpenAI(api_key=API_KEY, base_url=BASE_URL)

STOP_WORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "of", "to", "in", "for", "on", "with", "at", "by", "from", "as",
    "and", "or", "but", "if", "what", "how", "when", "where", "who",
    "which", "do", "does", "did", "can", "could", "should", "would",
}


def tokenize(text: str) -> list[str]:
    """Lowercases text, extracts alphanumeric words, and removes common filler words."""
    words = re.findall(r"\b[a-z0-9]+\b", text.lower())
    return [w for w in words if w not in STOP_WORDS]


def load_documents(folder_path: str = "documents") -> list[dict]:
    """Loads all .txt files from a folder and splits them into paragraphs."""
    if not os.path.exists(folder_path):
        raise FileNotFoundError(f"Folder not found: '{folder_path}'")

    chunks = []
    for filename in sorted(os.listdir(folder_path)):
        if filename.endswith(".txt"):
            file_path = os.path.join(folder_path, filename)
            with open(file_path, "r", encoding="utf-8") as file:
                content = file.read().strip()

            paragraphs = [p.strip() for p in content.split("\n\n") if p.strip()]
            if len(paragraphs) <= 1:
                paragraphs = [line.strip() for line in content.splitlines() if line.strip()]

            for paragraph in paragraphs:
                chunks.append({"source": filename, "text": paragraph})

    if not chunks:
        raise ValueError(f"No readable text paragraphs found inside '{folder_path}'.")

    return chunks


def search_relevant_chunks(question: str, chunks: list[dict], top_k: int = 2) -> list[dict]:
    """Computes smooth TF-IDF vectors and cosine similarity to retrieve top paragraphs."""
    tokenized_docs = [tokenize(chunk["text"]) for chunk in chunks]
    query_tokens = tokenize(question)

    if not query_tokens:
        return []

    num_docs = len(tokenized_docs)
    doc_freq = Counter()
    for tokens in tokenized_docs:
        doc_freq.update(set(tokens))

    # Smooth IDF formula: log((1 + N) / (1 + df)) + 1
    idf = {
        term: math.log((1 + num_docs) / (1 + freq)) + 1.0
        for term, freq in doc_freq.items()
    }

    def build_tfidf_vector(tokens: list[str]) -> dict[str, float]:
        counts = Counter(tokens)
        total = len(tokens)
        return {
            term: (count / total) * idf[term]
            for term, count in counts.items()
            if term in idf
        }

    query_vec = build_tfidf_vector(query_tokens)
    query_norm = math.sqrt(sum(val * val for val in query_vec.values()))
    if query_norm == 0.0:
        return []

    scored_results = []
    for chunk, doc_tokens in zip(chunks, tokenized_docs):
        doc_vec = build_tfidf_vector(doc_tokens)
        doc_norm = math.sqrt(sum(val * val for val in doc_vec.values()))
        if doc_norm == 0.0:
            continue

        dot_product = sum(
            q_val * doc_vec.get(term, 0.0) for term, q_val in query_vec.items()
        )
        similarity = dot_product / (query_norm * doc_norm)

        if similarity > 0.0:
            scored_results.append({
                "source": chunk["source"],
                "text": chunk["text"],
                "score": round(similarity, 4),
            })

    scored_results.sort(key=lambda item: item["score"], reverse=True)
    return scored_results[:top_k]


def generate_grounded_answer(question: str, matched_chunks: list[dict]) -> str:
    """Generates an answer using ONLY the retrieved document paragraphs."""
    if not matched_chunks:
        return "I could not find any relevant information in the documents to answer that question."

    context_blocks = [
        f"Source: {item['source']}\n{item['text']}" for item in matched_chunks
    ]
    formatted_context = "\n\n---\n\n".join(context_blocks)

    system_prompt = (
        "You are a strict Document Q&A assistant. "
        "Answer the user's question using ONLY the provided context below. "
        "If the answer is not explicitly contained in the context, state that the documents do not provide that information. "
        "Do not use outside knowledge or make assumptions."
    )

    user_prompt = (
        f"Context:\n{formatted_context}\n\n"
        f"Question: {question}\n\n"
        "Answer clearly and concisely based strictly on the context above:"
    )

    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.2,
        max_tokens=300,
    )

    return response.choices[0].message.content.strip()


def main():
    print("\n=== TXON Task 02: Document Keyword Search & Q&A ===")
    try:
        chunks = load_documents("documents")
        unique_files = len({c["source"] for c in chunks})
        print(f"Loaded {len(chunks)} paragraphs from {unique_files} text files.")
        print("Type your question below (or type 'exit' to quit).\n")

        while True:
            question = input("Your Question: ").strip()
            if not question:
                continue
            if question.lower() in {"exit", "quit"}:
                print("Exiting Document Q&A. Goodbye!")
                break

            matches = search_relevant_chunks(question, chunks, top_k=2)

            print("\n--- Retrieved Context ---")
            if not matches:
                print("No keyword/TF-IDF matches found.")
            else:
                for m in matches:
                    print(f"[{m['source']} | Similarity: {m['score']}] {m['text']}")

            print("\n--- AI Answer ---")
            answer = generate_grounded_answer(question, matches)
            print(answer)
            print("\n" + "=" * 55 + "\n")

    except Exception as error:
        print(f"\nError: {error}")


if __name__ == "__main__":
    main()

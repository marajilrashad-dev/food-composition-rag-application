import glob
import os
import sys

import faiss
import gradio as gr
import numpy as np
from fastembed import TextEmbedding
from groq import Groq
from pypdf import PdfReader

# ----------------------------- Settings ------------------------------------
PDF_NAME = "pakistan_food_table.pdf"      # put your PDF next to app.py
EMBED_MODEL = "BAAI/bge-small-en-v1.5"    # small model, low memory
LLM_MODEL = "llama-3.1-8b-instant"        # free on Groq
CHUNK_SIZE = 800
CHUNK_OVERLAP = 150
TOP_K = 8


# ----------------------------- Build index on startup ----------------------
def find_pdf():
    if os.path.exists(PDF_NAME):
        return PDF_NAME
    found = sorted(glob.glob("*.pdf"))
    if not found:
        raise FileNotFoundError(f"Put '{PDF_NAME}' in the same folder as app.py")
    return found[0]


def read_chunks(path):
    reader = PdfReader(path)
    chunks = []
    for page_no, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        start = 0
        while start < len(text):
            piece = text[start:start + CHUNK_SIZE].strip()
            if piece:
                chunks.append({"page": page_no, "text": piece})
            start += CHUNK_SIZE - CHUNK_OVERLAP
    return chunks


print("Loading embedding model...")
embedder = TextEmbedding(model_name=EMBED_MODEL)


def embed(texts):
    vectors = np.array(list(embedder.embed(texts)), dtype="float32")
    faiss.normalize_L2(vectors)
    return vectors


print("Reading PDF and building embeddings...")
CHUNKS = read_chunks(find_pdf())
if not CHUNKS:
    raise RuntimeError("No text found in the PDF (it may be a scanned image).")
VECTORS = embed([c["text"] for c in CHUNKS])
INDEX = faiss.IndexFlatIP(VECTORS.shape[1])
INDEX.add(VECTORS)
print(f"Ready: {len(CHUNKS)} chunks indexed.")


# ----------------------------- RAG -----------------------------------------
def answer_question(question):
    question = (question or "").strip()
    if not question:
        return "Please type a question.", ""

    api_key = os.environ.get("GROQ_API_KEY", "")
    if not api_key:
        return "GROQ_API_KEY is not set.", ""

    scores, ids = INDEX.search(embed([question]), min(TOP_K, len(CHUNKS)))
    hits = [CHUNKS[i] for i in ids[0] if i != -1]
    context = "\n\n".join(f"[Page {h['page']}]\n{h['text']}" for h in hits)

    system_prompt = (
        "You are a helpful nutrition assistant for the Pakistan Food Composition Table. "
        "Answer ONLY using the context below. The context may contain table rows with "
        "messy spacing, so read the columns carefully. Give numbers with their units. "
        "If the answer is not in the context, say exactly: "
        "'I could not find this in the Pakistan Food Composition Table.' "
        "Do not use outside knowledge. Mention the page number when you can."
    )
    try:
        client = Groq(api_key=api_key)
        response = client.chat.completions.create(
            model=LLM_MODEL,
            temperature=0.1,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}\n\nAnswer:"},
            ],
        )
        answer = response.choices[0].message.content
    except Exception as e:
        answer = f"Error: {e}"

    shown = "\n\n---\n\n".join(f"Page {h['page']}:\n{h['text']}" for h in hits)
    return answer, shown


# ----------------------------- UI ------------------------------------------
demo = gr.Interface(
    fn=answer_question,
    inputs=gr.Textbox(label="Your question", placeholder="e.g. How much iron is in spinach?"),
    outputs=[
        gr.Textbox(label="Answer", lines=8),
        gr.Textbox(label="Retrieved chunks (from the PDF)", lines=10),
    ],
    title="Pakistan Food Composition Chatbot",
    description="Ask anything about the Pakistan Food Composition Table. Answers come only from the PDF.",
    examples=[
        ["Which food has the most protein?"],
        ["How much iron is in spinach?"],
        ["Compare the calories of roti and rice."],
    ],
    flagging_mode="never",
)

if __name__ == "__main__":
    in_colab = "google.colab" in sys.modules
    demo.launch(
        server_name="0.0.0.0",
        server_port=int(os.environ.get("PORT", 7860)),
        share=in_colab,  # gives a public gradio.live link on Colab
    )

# Pakistan Food Composition RAG App (Gradio)

A free RAG chatbot that answers only from the Pakistan Food Composition Table PDF.

**Stack:** Python, Gradio, pypdf, FastEmbed, FAISS, Groq API (`llama-3.1-8b-instant`).

## How it works
1. On startup the PDF is read and cut into overlapping chunks.
2. Chunks become embeddings stored in a FAISS index.
3. Your question finds the closest chunks.
4. Groq answers using only those chunks, or says it could not find the answer.

## Files
- `app.py`, `requirements.txt`, `README.md`
- `pakistan_food_table.pdf` (add this yourself, same folder as `app.py`)

## Steps
1. **Code:** download the three files and add the PDF.
2. **GitHub:** create a new repository, click "uploading an existing file", drag in all four files, then click Commit.
3. **Render:** New > Web Service, connect the repository.
   - Build Command: `pip install -r requirements.txt`
   - Start Command: `python app.py`
   - Instance Type: Free
   - Environment variables: `GROQ_API_KEY` (free key from https://console.groq.com/keys) and `PYTHON_VERSION` = `3.11.9`

## Google Colab
```python
!pip install -r requirements.txt
import os
os.environ["GROQ_API_KEY"] = "your_key_here"
!python app.py
```
A public `gradio.live` link is printed automatically.

## Notes
- Render's free tier sleeps when idle, so the first visit can take 30-60 seconds.
- Never put your API key in the code or on GitHub.

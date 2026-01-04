# Gemini-based Chatbot (Flask)

Minimal Flask app that allows uploading PDF/images, extracts text, creates embeddings, and answers conversational queries using retrieved file context plus an external LLM (configurable for Gemini API).

Features
- Upload PDF and image files
- Extract text from files (PDF via PyPDF2, images via Tesseract OCR)
- Chunk text and build embeddings (local `sentence-transformers` by default)
- Simple persistent in-file vector store (JSON)
- Chat endpoint that retrieves relevant chunks and forwards conversation+context to a model endpoint (Gemini-compatible if configured)

Setup

1. Create a virtualenv and install dependencies:

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

2. (Optional) Install Tesseract for image OCR:

macOS (Homebrew):

```bash
brew install tesseract
```

3. Environment variables

Provide configuration via environment variables or a local `.env` file. Copy `.env.example` to `.env` and fill in your values for local development. Do not commit the `.env` file.

Important variables:

- `GEMINI_API_KEY` - your Gemini/Generative API key (required for live model calls)
- `GEMINI_API_URL` - full base URL for your Gemini chat/embeddings endpoint (optional)
- `GEMINI_MODEL` - model name to use when `GEMINI_API_URL` is not set (default: `gemini-1.5-mini`)
 - `GEMINI_MODEL` - model name to use when `GEMINI_API_URL` is not set (default: `gemini-2.5-flash`).
- `SENTENCE_TRANSFORMER_MODEL` - optional override for the local embedding model

Examples

Use a `.env` file (recommended):

```bash
cp .env.example .env
# edit .env and add your key
```

Or export variables in your shell (macOS/zsh):

```bash
export GEMINI_API_KEY="<YOUR_KEY>"
export GEMINI_MODEL="gemini-2.5-flash"
```

If you have the full generate endpoint URL, you can set `GEMINI_API_URL` instead:

```bash
export GEMINI_API_URL="https://generative.googleapis.com/v1beta2/models/gemini-1.5-mini:generate"
```

If `GEMINI_API_KEY`/`GEMINI_API_URL` are not set, the app will use a local SentenceTransformers model for embeddings and return a fallback chat response.

Node helper
-----------
This project includes a small Node helper `call_gemini.js` used to call the Generative Language
`generateContent` API for image+text requests. It requires Node 18+ (for global `fetch`).

Install Node (macOS/Homebrew):

```bash
brew install node
# verify
node --version
```

No extra npm packages are required if you run Node 18+. The Python app will invoke the helper
automatically when you POST an `image_base64` field to `/chat`.

Run

```bash
export FLASK_APP=app.py
flask run --host=0.0.0.0 --port=7860
```

Open `http://localhost:7860` to use the simple web UI.

Notes
- This is a prototype. Replace the `call_gemini_chat` and `call_gemini_embedding` functions in `app.py` with the exact request structure for the Gemini API you use.
- The vector store persists to `vector_store.json` in the project root.

Security note: do not commit your API key into source control. Use environment variables or a secrets manager.

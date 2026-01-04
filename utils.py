import os
import json
import uuid
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
import hashlib
_sbert = None


def _get_sbert():
    """Lazily load the SentenceTransformer model to avoid import-time downloads/errors."""
    global _sbert
    if _sbert is None:
        try:
            from sentence_transformers import SentenceTransformer
            EMBEDDING_MODEL_NAME = os.environ.get('SENTENCE_TRANSFORMER_MODEL', 'all-MiniLM-L6-v2')
            _sbert = SentenceTransformer(EMBEDDING_MODEL_NAME)
        except Exception:
            _sbert = None
    return _sbert
from PyPDF2 import PdfReader
from PIL import Image
import pytesseract
import requests



def extract_text_from_pdf(path):
    reader = PdfReader(path)
    texts = []
    for page in reader.pages:
        try:
            texts.append(page.extract_text() or '')
        except Exception:
            continue
    return '\n'.join(texts)


def extract_text_from_image(path):
    try:
        img = Image.open(path)
        text = pytesseract.image_to_string(img)
        return text
    except Exception:
        return ''


def chunk_text(text, chunk_size=800, overlap=100):
    if not text:
        return []
    words = text.split()
    chunks = []
    i = 0
    while i < len(words):
        chunk_words = words[i:i+chunk_size]
        chunk_text = ' '.join(chunk_words)
        chunks.append({'id': str(uuid.uuid4()), 'text': chunk_text})
        i += chunk_size - overlap
    return chunks


def compute_embedding(text):
    # Return a python list for JSON serialization
    if not text:
        return []
    model = _get_sbert()
    if model is not None:
        try:
            emb = model.encode(text)
            return emb.tolist()
        except Exception:
            # fall through to deterministic fallback
            pass

    # Deterministic fallback embedding (sha256 -> floats) so the app can run
    # even when sentence-transformers isn't available. This produces a fixed-size
    # vector (length 256) derived from the SHA-256 digest.
    digest = hashlib.sha256(text.encode('utf-8')).digest()
    # convert bytes to floats in [-1,1]
    vec = np.array([((b / 255.0) * 2.0 - 1.0) for b in digest], dtype=float)
    # If user code expects longer vectors, tile to 256 length
    if vec.shape[0] < 256:
        vec = np.tile(vec, int(np.ceil(256 / vec.shape[0])))[:256]
    return vec.tolist()


def _extract_text_from_model_response(data):
    """Try to extract a human-readable text answer from various model response shapes.

    Supports generativelanguage `candidates`, `output.contents`, and `choices` shapes.
    Returns a string if found, otherwise None.
    """
    try:
        if not isinstance(data, dict):
            return None

        # generativelanguage: candidates -> content
        if 'candidates' in data and isinstance(data['candidates'], list) and len(data['candidates']) > 0:
            cand = data['candidates'][0]
            if isinstance(cand, dict):
                # content may be a string
                if 'content' in cand and isinstance(cand['content'], str):
                    return cand['content']
                # content may be a list of pieces
                if 'content' in cand and isinstance(cand['content'], list):
                    texts = [p.get('text') for p in cand['content'] if isinstance(p, dict) and 'text' in p]
                    if texts:
                        return '\n'.join([t for t in texts if t])
                # content may be an object with `parts` array (e.g., { parts: [{text:..}] })
                if 'content' in cand and isinstance(cand['content'], dict) and 'parts' in cand['content'] and isinstance(cand['content']['parts'], list):
                    texts = [p.get('text') for p in cand['content']['parts'] if isinstance(p, dict) and 'text' in p]
                    if texts:
                        return '\n'.join([t for t in texts if t])

        # generativelanguage: output -> contents
        if 'output' in data and isinstance(data['output'], dict):
            out = data['output']
            if 'contents' in out and isinstance(out['contents'], list) and len(out['contents']) > 0:
                c0 = out['contents'][0]
                if isinstance(c0, dict) and 'text' in c0:
                    return c0['text']

        # older/completion shapes: choices -> message/content or text
        if 'choices' in data and isinstance(data['choices'], list) and len(data['choices']) > 0:
            c = data['choices'][0]
            if isinstance(c, dict):
                if 'message' in c and isinstance(c['message'], dict) and 'content' in c['message']:
                    return c['message']['content']
                if 'text' in c and isinstance(c['text'], str):
                    return c['text']

        return None
    except Exception:
        return None


def persist_store(path, store):
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(store, f)


def load_store(path):
    if not os.path.exists(path):
        return []
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)


def similarity_search(query_embedding, store, top_k=4):
    if not store:
        return []
    X = np.array([np.array(item['embedding']) for item in store])
    q = np.array(query_embedding).reshape(1, -1)
    sims = cosine_similarity(q, X)[0]
    idx = np.argsort(-sims)[:top_k]
    results = []
    for i in idx:
        results.append({'id': store[i]['id'], 'text': store[i]['text'], 'source': store[i].get('source'), 'score': float(sims[i])})
    return results


def call_gemini_chat(messages):
    """
    Calls Gemini-like chat API if `GEMINI_API_KEY` and `GEMINI_API_URL` are set.
    Otherwise returns a simple answer using retrieved context (echo style).
    Replace the request body with the exact Gemini API schema you need.
    """
    key = os.environ.get('GEMINI_API_KEY')
    url = os.environ.get('GEMINI_API_URL')
    model = os.environ.get('GEMINI_MODEL', 'gemini-2.5-flash')

    # If no API key is configured, return the fallback summary response
    if not key:
        user = next((m['content'] for m in messages if m['role'] == 'user'), '')
        context = '\n'.join([m['content'] for m in messages if m['role'] == 'system'])
        return (
            f"Context used:\n{context[:500]}\n\nAnswer (fallback): I read your question '{user}' and used the context above to generate a response."
            " To enable a real model, set `GEMINI_API_KEY` and `GEMINI_API_URL` or `GEMINI_MODEL` environment variables."
        )

    # Prefer Node helper to make the network call so JavaScript handles the Generative API.
    # Map our `messages` into `contents.parts` where each part is a text entry.
    parts = []
    for m in messages:
        if isinstance(m.get('content'), str):
            parts.append({'text': m['content']})

    # Use GEMINI_API_URL if provided, otherwise None (node helper will build default URL using model)
    api_url = os.environ.get('GEMINI_API_URL')
    resp = call_gemini_via_node(parts, model=model, api_url=api_url)

    # `resp` may be a dict (parsed JSON) or a string (error or raw text)
    if isinstance(resp, dict):
        data = resp
        # Try common Generative Language shapes
        if 'candidates' in data and isinstance(data['candidates'], list) and len(data['candidates']) > 0:
            cand = data['candidates'][0]
            if isinstance(cand, dict):
                if 'content' in cand and isinstance(cand['content'], str):
                    return cand['content']
                if 'content' in cand and isinstance(cand['content'], list):
                    texts = [p.get('text') for p in cand['content'] if isinstance(p, dict) and 'text' in p]
                    return '\n'.join([t for t in texts if t])
        if 'output' in data and isinstance(data['output'], dict):
            out = data['output']
            if 'contents' in out and isinstance(out['contents'], list) and len(out['contents']) > 0:
                c0 = out['contents'][0]
                if 'text' in c0:
                    return c0['text']
        if 'choices' in data and len(data['choices']) > 0:
            c = data['choices'][0]
            if 'message' in c and 'content' in c['message']:
                return c['message']['content']
            if 'text' in c:
                return c['text']

        return json.dumps(data)[:2000]
    else:
        return str(resp)


def call_gemini_generate_content(parts, model=None, api_url=None):
    """Send a Generative Language `generateContent` request using the API key from env.

    - `parts` should be a list of dicts where each dict is either `{'text': '...'}`
      or `{'inline_data': {'mime_type': 'image/png', 'data': '<base64>'}}`.
    - If `api_url` is provided, it will be used verbatim; otherwise we build a default
      URL using `model` or `GEMINI_MODEL` from env.
    The function will append `?key=<GEMINI_API_KEY>` to the URL automatically.
    """
    key = os.environ.get('GEMINI_API_KEY')
    if not key:
        return 'No GEMINI_API_KEY set in environment.'

    model = model or os.environ.get('GEMINI_MODEL', 'gemini-2.5-flash')
    if api_url:
        request_url = api_url
    else:
        request_url = f'https://generativelanguage.googleapis.com/v1/models/{model}:generateContent'

    sep = '&' if '?' in request_url else '?'
    request_url = request_url + sep + f'key={key}'

    headers = {'Content-Type': 'application/json'}
    payload = {'contents': [{'parts': parts}]}

    try:
        resp = requests.post(request_url, headers=headers, json=payload, timeout=60)
        resp.raise_for_status()
        data = resp.json()
        # Log full raw model response for debugging (server-side)
        try:
            print('\n[Model raw response]')
            print(json.dumps(data))
        except Exception:
            pass

        # Extract readable text and return it; fall back to truncated JSON if extraction fails
        text = _extract_text_from_model_response(data)
        if text:
            return text
        return json.dumps(data)[:2000]
    except Exception as e:
        return f'Error calling generateContent API: {e}'


def call_gemini_via_node(parts, model=None, api_url=None, timeout=60):
    """Invoke the Node helper `call_gemini.js` to send a generateContent request.

    Returns the parsed JSON response or an error string.
    """
    import subprocess
    payload = {'parts': parts}
    if model:
        payload['model'] = model
    if api_url:
        payload['api_url'] = api_url

    try:
        proc = subprocess.run(['node', 'call_gemini.js'], input=json.dumps(payload), text=True,
                              capture_output=True, timeout=timeout)
        if proc.returncode != 0:
            # try to parse stderr as JSON
            try:
                err = json.loads(proc.stderr.strip())
                return f"Node helper error: {err.get('error') or proc.stderr.strip()}"
            except Exception:
                return f'Node helper failed: {proc.stderr.strip() or proc.stdout.strip()}'
        # stdout should be JSON; parse and extract text where possible
        try:
            data = json.loads(proc.stdout)
            # Log full raw model response on the server for debugging
            try:
                print('\n[Model raw response from node helper]')
                print(json.dumps(data))
            except Exception:
                pass

            text = _extract_text_from_model_response(data)
            if text:
                return text
            return data
        except Exception:
            return proc.stdout
    except Exception as e:
        return f'Error invoking node helper: {e}'

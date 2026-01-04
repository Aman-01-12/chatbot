import os
import io
import json
import math
from dotenv import load_dotenv
from flask import Flask, request, jsonify, render_template, send_from_directory
from werkzeug.utils import secure_filename

# Load `.env` into environment early so modules that read env at import-time get values
load_dotenv()

from utils import (extract_text_from_pdf, extract_text_from_image,
                   chunk_text, compute_embedding, persist_store,
                   load_store, similarity_search, call_gemini_chat, call_gemini_generate_content,
                   _extract_text_from_model_response)

UPLOAD_FOLDER = 'uploads'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

app = Flask(__name__, static_folder='static', template_folder='templates')
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

VECTOR_STORE_FILE = 'vector_store.json'

# Load or initialize vector store
vector_store = load_store(VECTOR_STORE_FILE)

# Simple in-memory conversation history per session
conversations = {}


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/upload', methods=['POST'])
def upload():
    # Accept a file and process text
    if 'file' not in request.files:
        return jsonify({'error': 'no file part'}), 400
    f = request.files['file']
    if f.filename == '':
        return jsonify({'error': 'no selected file'}), 400
    filename = secure_filename(f.filename)
    path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    f.save(path)

    # Extract text depending on filetype
    text = ''
    if filename.lower().endswith('.pdf'):
        text = extract_text_from_pdf(path)
    else:
        # treat as image
        text = extract_text_from_image(path)

    # Chunk and embed
    chunks = chunk_text(text)
    for chunk in chunks:
        emb = compute_embedding(chunk['text'])
        vector_store.append({'id': chunk['id'], 'text': chunk['text'], 'embedding': emb, 'source': filename})

    persist_store(VECTOR_STORE_FILE, vector_store)

    return jsonify({'status': 'ok', 'chunks_added': len(chunks)})


@app.route('/chat', methods=['POST'])
def chat():
    data = request.json
    session_id = data.get('session_id', 'default')
    message = data.get('message', '')
    image_b64 = data.get('image_base64')
    if session_id not in conversations:
        conversations[session_id] = []

    conversations[session_id].append({'role': 'user', 'content': message})

    # retrieve relevant context
    topk = data.get('top_k', 4)
    query_emb = compute_embedding(message)
    results = similarity_search(query_emb, vector_store, top_k=topk)

    # Build prompt/context
    context_text = '\n---\n'.join([r['text'] for r in results])

    system_prompt = (
        "You are a helpful assistant. If file context is provided, use it to ground your answers. "
        "When context is present, prefer factual information from the context and avoid inventing details. "
        "If no context is provided, answer using your general knowledge and reasoning. Be concise and helpful."
    )

    messages = [{'role': 'system', 'content': system_prompt}]
    # Only include context when we actually retrieved something useful
    if context_text.strip():
        messages.append({'role': 'system', 'content': f'Context:\n{context_text}'})
    messages.append({'role': 'user', 'content': message})

    # If an image is provided, prefer the `generateContent` flow that accepts inline image data
    if image_b64:
        # Build parts: system prompt, context, user instruction, then inline image
        parts = []
        parts.append({'text': system_prompt})
        parts.append({'text': f'Context:\n{context_text}'})
        parts.append({'text': message})
        parts.append({'inline_data': {'mime_type': 'image/png', 'data': image_b64}})
        # Use Node.js helper to call the Generative Language API
        resp = call_gemini_via_node(parts)
        # resp may be dict (parsed JSON) or string
        if isinstance(resp, dict):
            # attempt to extract text similar to call_gemini_generate_content
            if 'candidates' in resp and len(resp['candidates'])>0:
                c = resp['candidates'][0]
                if isinstance(c, dict) and 'content' in c and isinstance(c['content'], str):
                    reply = c['content']
                else:
                    reply = json.dumps(resp)[:2000]
            else:
                reply = json.dumps(resp)[:2000]
        else:
            reply = str(resp)
    else:
        # Call Gemini/chat endpoint (or fallback)
        reply = call_gemini_chat(messages)

    # Normalize reply: ensure we return a plain text string to the client
    if isinstance(reply, dict):
        extracted = _extract_text_from_model_response(reply)
        if extracted:
            reply_text = extracted
        else:
            reply_text = json.dumps(reply)[:2000]
    else:
        reply_text = str(reply)

    conversations[session_id].append({'role': 'assistant', 'content': reply_text})

    return jsonify({'reply': reply_text, 'retrieved': [r['source'] for r in results]})


@app.route('/files')
def list_files():
    files = []
    for item in vector_store:
        files.append({'id': item['id'], 'source': item['source'], 'text_preview': item['text'][:120]})
    return jsonify(files)


if __name__ == '__main__':
    app.run(host='0.0.0.0', port=7860, debug=True)

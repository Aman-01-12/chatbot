#!/usr/bin/env node
// Node helper to call the Google Generative Language `generateContent` endpoint.
// Reads a JSON object from stdin with fields: { model, api_url (optional), parts }
// where `parts` is an array of parts (e.g., {text: '...'} and inline_data entries).
// Writes the JSON response to stdout.

async function main() {
  try {
    const fs = await import('fs');
    const input = fs.readFileSync(0, 'utf8');
    const payload = JSON.parse(input || '{}');

    const model = payload.model || process.env.GEMINI_MODEL || 'gemini-2.5-flash';
    const apiUrl = payload.api_url || `https://generativelanguage.googleapis.com/v1/models/${model}:generateContent`;
    const apiKey = process.env.GEMINI_API_KEY;
    if (!apiKey) {
      console.error(JSON.stringify({ error: 'GEMINI_API_KEY not set in environment' }));
      process.exit(2);
    }

    const url = apiUrl.includes('?') ? `${apiUrl}&key=${apiKey}` : `${apiUrl}?key=${apiKey}`;

    const parts = payload.parts || [];
    const body = { contents: [{ parts }] };

    // Use global fetch (Node 18+). If unavailable, instruct user to run Node 18+.
    if (typeof fetch !== 'function') {
      // dynamic import of node-fetch fallback is avoided; require Node 18+.
      console.error(JSON.stringify({ error: 'Global fetch is not available. Please run with Node 18+.' }));
      process.exit(3);
    }

    const resp = await fetch(url, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    });

    const data = await resp.json();

    // Try to extract a human-readable text answer from common model response shapes.
    function extractText(d) {
      try {
        if (!d || typeof d !== 'object') return null;
        // candidates -> content (string or list)
        if (Array.isArray(d.candidates) && d.candidates.length > 0) {
          const cand = d.candidates[0];
          if (cand && typeof cand === 'object') {
            // content can be a string
            if (typeof cand.content === 'string') return cand.content;
            // content can be an array of pieces
            if (Array.isArray(cand.content)) {
              const texts = cand.content.map(p => (p && typeof p === 'object' ? p.text || null : null)).filter(Boolean);
              if (texts.length) return texts.join('\n');
            }
            // content can be an object with a `parts` array (common in some responses)
            if (cand.content && typeof cand.content === 'object' && Array.isArray(cand.content.parts)) {
              const texts = cand.content.parts.map(p => (p && typeof p === 'object' ? p.text || null : null)).filter(Boolean);
              if (texts.length) return texts.join('\n');
            }
          }
        }

        // output -> contents -> text
        if (d.output && Array.isArray(d.output.contents) && d.output.contents.length > 0) {
          const c0 = d.output.contents[0];
          if (c0 && typeof c0.text === 'string') return c0.text;
        }

        // choices -> message.content or text
        if (Array.isArray(d.choices) && d.choices.length > 0) {
          const c = d.choices[0];
          if (c && typeof c === 'object') {
            if (c.message && typeof c.message.content === 'string') return c.message.content;
            if (typeof c.text === 'string') return c.text;
          }
        }

        return null;
      } catch (e) {
        return null;
      }
    }

    const text = extractText(data);
    if (text) {
      // Print only the extracted text so the Python wrapper receives plain text.
      console.log(text);
    } else {
      // Fall back to printing the full raw JSON for debugging/compatibility.
      console.log(JSON.stringify(data));
    }
  } catch (e) {
    console.error(JSON.stringify({ error: String(e) }));
    process.exit(1);
  }
}

main();

// Client HTTP : jeton JWT (localStorage), erreurs lisibles, flux SSE pour le chat.

const KEY = "atlas.session";

export const session = {
  get() { try { return JSON.parse(localStorage.getItem(KEY)) || null; } catch { return null; } },
  set(v) { localStorage.setItem(KEY, JSON.stringify(v)); },
  clear() { localStorage.removeItem(KEY); },
};

export class ApiError extends Error {
  constructor(status, detail) {
    super(typeof detail === "string" ? detail : detail?.message || JSON.stringify(detail));
    this.status = status; this.detail = detail;
  }
}

async function request(method, path, body, { raw = false, form = false } = {}) {
  const s = session.get();
  const headers = {};
  if (s?.token) headers.Authorization = `Bearer ${s.token}`;
  if (body && !form) headers["Content-Type"] = "application/json";
  const r = await fetch(path, { method, headers, body: body ? (form ? body : JSON.stringify(body)) : undefined });
  if (r.status === 401 && s?.token) { session.clear(); location.hash = "#/login"; location.reload(); }
  if (!r.ok) {
    let d; try { d = (await r.json()).detail; } catch { d = r.statusText; }
    throw new ApiError(r.status, d);
  }
  return raw ? r : r.json();
}

export const api = {
  get: (p) => request("GET", p),
  post: (p, b) => request("POST", p, b || {}),
  del: (p) => request("DELETE", p),
  upload: (p, fd) => request("POST", p, fd, { form: true }),
  blob: async (p, b) => (await request("POST", p, b, { raw: true })).blob(),

  // POST + text/event-stream (fetch : EventSource ne permet pas le POST)
  async stream(path, body, onEvent) {
    const s = session.get();
    const r = await fetch(path, { method: "POST", headers: { "Content-Type": "application/json", Authorization: `Bearer ${s?.token}` }, body: JSON.stringify(body) });
    if (!r.ok) { let d; try { d = (await r.json()).detail; } catch { d = r.statusText; } throw new ApiError(r.status, d); }
    const reader = r.body.getReader();
    const dec = new TextDecoder();
    let buf = "";
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      buf += dec.decode(value, { stream: true });
      let i;
      while ((i = buf.indexOf("\n\n")) >= 0) {
        const chunk = buf.slice(0, i); buf = buf.slice(i + 2);
        const line = chunk.split("\n").find((l) => l.startsWith("data: "));
        if (line) onEvent(JSON.parse(line.slice(6)));
      }
    }
  },
};

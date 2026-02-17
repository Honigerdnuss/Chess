# viewer.py
# UCI-Viewer mit Legal-Move-Highlighting + Last-Move-Anzeige (minimal-invasiv):
# - Board bleibt im Hauptprogramm
# - Viewer rendert SVG und berechnet legale Züge aus der zuletzt gesehenen FEN (update(board))
# - Viewer sendet nur UCI-Strings (legal) via Queue
# - Flip betrifft nur die Darstellung
# - Auswahl löschen: gleiche Startfeld nochmal anklicken, Esc, oder Rechtsklick
# - Zeigt letzten gemachten Zug (board.peek()) im SVG + als Text
# - Keine Server-Logs

import json
import queue
import threading
import tempfile
import webbrowser
from functools import partial
from http.server import ThreadingHTTPServer, SimpleHTTPRequestHandler
from pathlib import Path
from typing import Optional
from urllib.parse import urlparse, parse_qs

import chess
import chess.svg


class _QuietHandler(SimpleHTTPRequestHandler):
    def log_message(self, format, *args):
        pass


class SvgBoardViewer:
    def __init__(self, refresh_ms: int = 200, open_browser: bool = True):
        self._tmpdir = Path(tempfile.mkdtemp())
        self._svg_path = self._tmpdir / "position.svg"
        self._html_path = self._tmpdir / "index.html"
        self._moves: "queue.Queue[str]" = queue.Queue()

        self._lock = threading.Lock()
        self._flipped = False
        b0 = chess.Board()
        self._last_fen = b0.fen()
        self._last_move_uci = ""  # derived from board.peek() in update()

        self._html_path.write_text(self._make_html(refresh_ms), encoding="utf-8")

        handler = partial(self._make_handler_class(), directory=str(self._tmpdir))
        self._server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
        self._port = self._server.server_address[1]
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()

        self._write_svg_from_fen()

        if open_browser:
            webbrowser.open(f"http://127.0.0.1:{self._port}/index.html")

    # --- API fürs Hauptprogramm ---

    def update(self, board: chess.Board) -> None:
        with self._lock:
            self._last_fen = board.fen()
            self._last_move_uci = board.peek().uci() if board.move_stack else ""
        self._write_svg_from_fen()

    def poll_move(self) -> Optional[str]:
        try:
            return self._moves.get_nowait()
        except queue.Empty:
            return None

    def wait_move(self, timeout=None) -> Optional[str]:
        try:
            return self._moves.get(timeout=timeout)
        except queue.Empty:
            return None

    def close(self) -> None:
        self._server.shutdown()

    # --- intern ---

    def _board_from_last(self) -> chess.Board:
        with self._lock:
            return chess.Board(self._last_fen)

    def _write_svg_from_fen(self) -> None:
        b = self._board_from_last()
        with self._lock:
            orientation = chess.BLACK if self._flipped else chess.WHITE
            last_uci = self._last_move_uci

        lastmove = None
        if last_uci:
            try:
                lastmove = chess.Move.from_uci(last_uci)
            except Exception:
                lastmove = None

        svg = chess.svg.board(
            board=b,
            orientation=orientation,
            coordinates=False,
            lastmove=lastmove,
        )
        self._svg_path.write_text(svg, encoding="utf-8")

    def _legal_uci_from(self, from_sq: str) -> list[str]:
        try:
            from_square = chess.parse_square(from_sq)
        except Exception:
            return []
        b = self._board_from_last()
        out: list[str] = []
        for mv in b.legal_moves:
            if mv.from_square == from_square:
                out.append(mv.uci())
        return out

    def _make_handler_class(self):
        viewer = self

        class Handler(_QuietHandler):
            def do_POST(self):
                if self.path == "/move":
                    viewer._handle_move(self)
                    return
                if self.path == "/flip":
                    viewer._handle_flip(self)
                    return
                self.send_error(404, "Not found")

            def do_GET(self):
                parsed = urlparse(self.path)

                if parsed.path == "/moves":
                    qs = parse_qs(parsed.query)
                    frm = (qs.get("from", [""])[0] or "").strip()
                    moves = viewer._legal_uci_from(frm)
                    viewer._send_json(self, 200, {"ok": True, "from": frm, "uci": moves})
                    return

                if parsed.path == "/state":
                    with viewer._lock:
                        payload = {
                            "ok": True,
                            "flipped": viewer._flipped,
                            "last_move_uci": viewer._last_move_uci,
                        }
                    viewer._send_json(self, 200, payload)
                    return

                super().do_GET()

        return Handler

    def _handle_move(self, handler: SimpleHTTPRequestHandler) -> None:
        try:
            length = int(handler.headers.get("Content-Length", "0"))
            raw = handler.rfile.read(length).decode("utf-8")
            data = json.loads(raw) if raw else {}
            uci = (data.get("uci") or "").strip()
            if not uci:
                raise ValueError("empty move")

            # Legalität gegen letzte Stellung prüfen
            b = self._board_from_last()
            try:
                mv = b.parse_uci(uci)
            except Exception:
                raise ValueError("invalid uci")

            if mv not in b.legal_moves:
                raise ValueError("illegal move")

            self._moves.put(uci)
            self._send_json(handler, 200, {"ok": True})
        except Exception as e:
            self._send_json(handler, 400, {"ok": False, "error": str(e)})

    def _handle_flip(self, handler: SimpleHTTPRequestHandler) -> None:
        with self._lock:
            self._flipped = not self._flipped
            flipped = self._flipped
        self._write_svg_from_fen()
        self._send_json(handler, 200, {"ok": True, "flipped": flipped})

    @staticmethod
    def _send_json(handler: SimpleHTTPRequestHandler, code: int, payload: dict) -> None:
        body = json.dumps(payload).encode("utf-8")
        handler.send_response(code)
        handler.send_header("Content-Type", "application/json; charset=utf-8")
        handler.send_header("Content-Length", str(len(body)))
        handler.end_headers()
        handler.wfile.write(body)

    @staticmethod
    def _make_html(refresh_ms: int) -> str:
        return f"""<!doctype html>
<html>
  <head>
    <meta charset="utf-8">
    <title>Board</title>
    <style>
      body {{
        margin: 0;
        height: 100vh;
        display: grid;
        place-items: center;
        font-family: system-ui, -apple-system, Segoe UI, Roboto, Arial, sans-serif;
      }}
      #wrap {{
        width: min(92vmin, 900px);
        aspect-ratio: 1 / 1;
        position: relative;
        user-select: none;
      }}
      #img {{ width: 100%; height: 100%; display: block; }}
      #grid {{
        position: absolute;
        inset: 0;
        display: grid;
        grid-template-columns: repeat(8, 1fr);
        grid-template-rows: repeat(8, 1fr);
      }}
      .cell {{
        cursor: pointer;
        position: relative; /* for ::after marker */
      }}
      .sel {{
        outline: 4px solid rgba(0,0,0,0.70);
        outline-offset: -4px;
      }}
      /* clearer legal destination markers */
      .legal {{
        box-shadow: inset 0 0 0 4px rgba(0,0,0,0.60);
        background: rgba(0,0,0,0.16);
      }}
      .legal::after {{
        content:"";
        position:absolute;
        left:50%;
        top:50%;
        width:18%;
        height:18%;
        transform:translate(-50%,-50%);
        border-radius:999px;
        background: rgba(0,0,0,0.70);
      }}

      #bar {{
        width: min(92vmin, 900px);
        display: flex;
        justify-content: space-between;
        gap: 10px;
        align-items: center;
        margin-top: 10px;
        font-size: 14px;
        opacity: 0.9;
      }}
      button {{ padding: 6px 10px; font-size: 14px; }}
      code {{ font-size: 13px; }}
      #left {{
        overflow: hidden;
        text-overflow: ellipsis;
        white-space: nowrap;
        max-width: 70%;
      }}
    </style>
  </head>
  <body>
    <div id="wrap">
      <img id="img" alt="board"/>
      <div id="grid"></div>
    </div>
    <div id="bar">
      <div id="left">
        <span id="status">Click a piece (from), then a destination (to). (Esc/right click clears)</span>
        <code id="lastmove" style="margin-left:10px;"></code>
      </div>
      <button id="flip">Flip</button>
    </div>

    <script>
      const img = document.getElementById('img');
      const grid = document.getElementById('grid');
      const status = document.getElementById('status');
      const lastmoveEl = document.getElementById('lastmove');
      const flipBtn = document.getElementById('flip');

      let flipped = false;

      function reloadImg() {{
        img.src = 'position.svg?t=' + Date.now();
      }}

      async function getJson(path) {{
        const res = await fetch(path);
        return await res.json();
      }}

      async function postJson(path, bodyObj) {{
        const res = await fetch(path, {{
          method: 'POST',
          headers: {{'Content-Type': 'application/json'}},
          body: JSON.stringify(bodyObj || {{}})
        }});
        return await res.json();
      }}

      async function refreshState() {{
        try {{
          const st = await getJson('/state');
          if (st && st.ok) {{
            flipped = !!st.flipped;
            lastmoveEl.textContent = st.last_move_uci ? ("last: " + st.last_move_uci) : "";
          }}
        }} catch (_) {{}}
      }}

      reloadImg();
      refreshState();
      setInterval(() => {{ reloadImg(); refreshState(); }}, {refresh_ms});

      const files = ['a','b','c','d','e','f','g','h'];

      let fromSq = null;
      let fromEl = null;

      let legalUci = new Set();   // full UCI strings
      let legalTo = new Set();    // to-squares for highlight

      function setStatus(msg) {{ status.textContent = msg; }}

      function squareForCell(row, col) {{
        // row: 0..7 top->bottom, col: 0..7 left->right
        if (!flipped) {{
          return files[col] + String(8 - row);
        }} else {{
          return files[7 - col] + String(1 + row);
        }}
      }}

      function clearHighlights() {{
        for (const el of grid.children) el.classList.remove('legal');
      }}

      function applyHighlights() {{
        clearHighlights();
        let idx = 0;
        for (let row = 0; row < 8; row++) {{
          for (let col = 0; col < 8; col++) {{
            const el = grid.children[idx++];
            const sq = squareForCell(row, col);
            if (legalTo.has(sq)) el.classList.add('legal');
          }}
        }}
      }}

      function clearSel() {{
        if (fromEl) fromEl.classList.remove('sel');
        fromSq = null;
        fromEl = null;
        legalUci.clear();
        legalTo.clear();
        clearHighlights();
      }}

      document.addEventListener('keydown', (e) => {{
        if (e.key === 'Escape') {{
          clearSel();
          setStatus("Selection cleared.");
        }}
      }});

      async function fetchLegalFrom(frm) {{
        const data = await getJson('/moves?from=' + encodeURIComponent(frm));
        const arr = (data && data.uci) ? data.uci : [];
        legalUci = new Set(arr);

        legalTo = new Set();
        for (const u of arr) {{
          if (u.length >= 4) legalTo.add(u.slice(2,4)); // to-square
        }}
        applyHighlights();
        return arr;
      }}

      function promotionChoicesFor(fromSq, toSq) {{
        const opts = [];
        for (const u of legalUci) {{
          if (u.startsWith(fromSq + toSq) && u.length === 5) {{
            const p = u[4];
            if (!opts.includes(p)) opts.push(p);
          }}
        }}
        return opts;
      }}

      function choosePromotion(opts) {{
        const msg = "Promote to: " + opts.join(", ") + " (cancel = no move)";
        const p = prompt(msg, opts.includes('q') ? 'q' : opts[0]);
        if (p === null) return null;
        const c = p.trim().toLowerCase();
        if (opts.includes(c)) return c;
        return null;
      }}

      async function sendMove(uci) {{
        const data = await postJson('/move', {{uci}});
        if (data.ok) {{
          setStatus("Sent: " + uci);
          return true;
        }} else {{
          setStatus("Illegal: " + (data.error || "move"));
          return false;
        }}
      }}

      // Grid bauen
      for (let row = 0; row < 8; row++) {{
        for (let col = 0; col < 8; col++) {{
          const el = document.createElement('div');
          el.className = 'cell';

          el.addEventListener('click', async () => {{
            const sq = squareForCell(row, col);

            // Startfeld nochmal anklicken => reset
            if (fromSq && sq === fromSq) {{
              clearSel();
              setStatus("Selection cleared.");
              return;
            }}

            if (!fromSq) {{
              fromSq = sq;
              fromEl = el;
              el.classList.add('sel');

              const moves = await fetchLegalFrom(fromSq);
              if (moves.length === 0) {{
                setStatus("No legal moves from " + fromSq + " (wrong piece or not your turn).");
              }} else {{
                setStatus("From: " + fromSq + " → choose destination.");
              }}
              return;
            }}

            const toSq = sq;

            if (!legalTo.has(toSq)) {{
              setStatus("Not a legal destination: " + toSq);
              return;
            }}

            const promoOpts = promotionChoicesFor(fromSq, toSq);
            let uci = fromSq + toSq;

            if (promoOpts.length > 0) {{
              const chosen = choosePromotion(promoOpts);
              if (chosen === null) {{
                setStatus("Promotion cancelled.");
                return;
              }}
              uci = uci + chosen;
            }}

            if (!legalUci.has(uci)) {{
              setStatus("Not a legal move: " + uci);
              return;
            }}

            const ok = await sendMove(uci);
            if (ok) {{
              clearSel();
              refreshState(); // zeigt "Sent" nicht an, aber aktualisiert lastmove nach update(board)
            }}
          }});

          el.addEventListener('contextmenu', (e) => {{
            e.preventDefault();
            clearSel();
            setStatus("Selection cleared.");
          }});

          grid.appendChild(el);
        }}
      }}

      flipBtn.addEventListener('click', async () => {{
        const data = await postJson('/flip', {{}});
        if (data.ok) {{
          flipped = !!data.flipped;
          clearSel();
          setStatus(flipped ? "Flipped." : "Normal.");
          reloadImg();
          refreshState();
        }}
      }});
    </script>
  </body>
</html>"""

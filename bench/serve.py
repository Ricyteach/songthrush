"""Test server: serve.py PORT [iso]. /m/... serves lab files; with "iso" the two headers for threads are sent."""
import http.server, sys, os
R = os.path.abspath(os.path.join(os.path.dirname(__file__), '..')); ISO = 'iso' in sys.argv
class H(http.server.SimpleHTTPRequestHandler):
    extensions_map = {**http.server.SimpleHTTPRequestHandler.extensions_map, '.mjs': 'text/javascript', '.js': 'text/javascript', '.wasm': 'application/wasm'}
    def __init__(s, *a, **k): super().__init__(*a, directory=R, **k)
    def log_message(s, *a): pass
    def end_headers(s):
        s.send_header('Cache-Control', 'no-store')
        if ISO: s.send_header('Cross-Origin-Opener-Policy', 'same-origin'); s.send_header('Cross-Origin-Embedder-Policy', 'require-corp')
        super().end_headers()
http.server.ThreadingHTTPServer(('127.0.0.1', int(sys.argv[1])), H).serve_forever()

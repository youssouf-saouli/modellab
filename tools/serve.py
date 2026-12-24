"""Open the website on this computer. Uses only Python itself: nothing to install."""
import sys
import threading
import webbrowser
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

port = int(sys.argv[1]) if len(sys.argv) > 1 else 8000
# Windows can have a wrong type for .js in its registry, and browsers then refuse to run the file
SimpleHTTPRequestHandler.extensions_map.update({".js": "text/javascript", ".mjs": "text/javascript", ".onnx": "application/octet-stream", ".json": "application/json"})
web = Path(__file__).resolve().parents[1] / "web"
server = ThreadingHTTPServer(("127.0.0.1", port), partial(SimpleHTTPRequestHandler, directory=str(web)))
print(f"ModelLab is on http://localhost:{port}  (Ctrl+C to stop)")
threading.Timer(1, webbrowser.open, [f"http://localhost:{port}"]).start()
try:
    server.serve_forever()
except KeyboardInterrupt:
    pass

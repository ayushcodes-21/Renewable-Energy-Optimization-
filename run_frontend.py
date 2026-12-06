"""
RenewableAI - Dedicated Frontend Server
Serves the website/ directory on port 5500 with proper MIME types
and cache-busting headers for smooth local development and presentation.
"""

import http.server
import socketserver
import os
import sys

PORT = 5500
DIRECTORY = os.path.abspath(os.path.join(os.path.dirname(__file__), "website"))

class RenewableAIHandler(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=DIRECTORY, **kwargs)

    def end_headers(self):
        # Prevent stale browser caching during development and presentations
        self.send_header("Cache-Control", "no-cache, no-store, must-revalidate")
        self.send_header("Pragma", "no-cache")
        self.send_header("Expires", "0")
        super().end_headers()

# Guarantee standard MIME types regardless of host OS registry configuration
RenewableAIHandler.extensions_map.update({
    ".css": "text/css; charset=utf-8",
    ".js": "application/javascript; charset=utf-8",
    ".json": "application/json; charset=utf-8",
    ".html": "text/html; charset=utf-8",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".svg": "image/svg+xml",
})

if __name__ == "__main__":
    # Allow port reuse to avoid 'address already in use' errors on quick restarts
    socketserver.TCPServer.allow_reuse_address = True
    
    print("=" * 60)
    print(" RenewableAI - Frontend Web Server")
    print(" Techno India University, Kolkata")
    print("=" * 60)
    print(f" Serving directory : {DIRECTORY}")
    print(f" Frontend URL      : http://localhost:{PORT}")
    print(f" Network URL       : http://127.0.0.1:{PORT}")
    print(" Press Ctrl+C to stop the server.")
    print("=" * 60)

    try:
        with socketserver.TCPServer(("0.0.0.0", PORT), RenewableAIHandler) as httpd:
            httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nServer stopped.")
        sys.exit(0)

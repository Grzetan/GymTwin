import os, subprocess, hmac
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
T = "Bearer " + os.environ["SRV_TOKEN"]
class H(BaseHTTPRequestHandler):
    def ok(self):
        if hmac.compare_digest(self.headers.get("Authorization", ""), T): return True
        self.send_response(403); self.end_headers(); return False
    def send(self, b, c=200):
        self.send_response(c); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)
    def body(self): return self.rfile.read(int(self.headers.get("Content-Length", 0)))
    def do_POST(self):
        if not self.ok(): return
        try:
            r = subprocess.run(["bash", "-c", self.body().decode()], capture_output=True, timeout=80)
            self.send(r.stdout + r.stderr + f"\n[exit {r.returncode}]".encode())
        except subprocess.TimeoutExpired: self.send(b"[timeout]")
    def do_PUT(self):
        if not self.ok(): return
        open("/workspace/" + os.path.basename(self.path), "wb").write(self.body()); self.send(b"ok")
    def do_GET(self):
        if not self.ok(): return
        p = "/workspace/" + os.path.basename(self.path)
        if os.path.isfile(p): self.send(open(p, "rb").read())
        else: self.send(b"ready")
os.makedirs("/workspace", exist_ok=True)
ThreadingHTTPServer(("0.0.0.0", 8000), H).serve_forever()

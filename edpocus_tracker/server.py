"""WebSocket feed for the trainer (ui/tracker-probe.js): ws://localhost:8765, one JSON message per camera frame."""
import json
import threading


class Server:
    def __init__(self, port=8765, host="127.0.0.1"):
        self.port, self.host = port, host
        self.clients = set(); self.lock = threading.Lock(); self.error = None; self.sent = 0
        self._srv = None
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        try:
            from websockets.sync.server import serve
        except Exception as e:
            self.error = "websockets missing: %s" % e; return

        def handler(ws):
            with self.lock:
                self.clients.add(ws)
            try:
                for _ in ws:
                    pass
            except Exception:
                pass
            finally:
                with self.lock:
                    self.clients.discard(ws)
        try:
            with serve(handler, self.host, self.port, compression=None) as srv:
                self._srv = srv
                srv.serve_forever()
        except OSError as e:
            self.error = "Port %d is busy (is another copy running?)" % self.port

    def n_clients(self):
        with self.lock:
            return len(self.clients)

    def send(self, msg):
        data = json.dumps(msg)
        with self.lock:
            cl = list(self.clients)
        for ws in cl:
            try:
                ws.send(data); self.sent += 1
            except Exception:
                with self.lock:
                    self.clients.discard(ws)

    def close(self):
        if self._srv:
            self._srv.shutdown()

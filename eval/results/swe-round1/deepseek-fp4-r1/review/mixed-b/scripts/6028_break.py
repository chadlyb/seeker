# prepend_scheme_if_needed on URL forms, and a real authenticated proxy on loopback.
import base64
import http.server
import socketserver
import threading
import requests
from requests.utils import prepend_scheme_if_needed as p, get_auth_from_url as g

for u in ['user:pass@proxy.example:8080', 'user@proxy.example:8080', 'user:@proxy.example:8080',
          'http://user:pass@h:1', '//user:pass@h:1', 'u%40x:p%3Ass@h:1/path?q=1', 'user:pass@[::1]:8080',
          '[::1]:8080', 'h:1', 'h', 'example.com/path', 'user:p@ss@h:1', 'u:p@h', '', '/path',
          'socks5://u:p@h:1', 'HTTP://U:P@H:1']:
    try:
        r = p(u, 'http')
        print(repr(u), '=>', repr(r), 'auth', g(r))
    except Exception as e:
        print(repr(u), '=> EXC', type(e).__name__, e)

seen = []
GOOD = {'Basic ' + base64.b64encode(x).decode() for x in (b'user:pass', b'user:pa ss')}


class H(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        a = self.headers.get('Proxy-Authorization')
        seen.append(a)
        self.send_response(200 if a in GOOD else 407)
        self.send_header('Content-Length', '0')
        self.end_headers()

    def log_message(self, *a):
        pass


s = socketserver.ThreadingTCPServer(('127.0.0.1', 0), H)
port = s.server_address[1]
threading.Thread(target=s.serve_forever, daemon=True).start()
for pr in [f'user:pass@127.0.0.1:{port}', f'http://user:pass@127.0.0.1:{port}',
           f'user:pa%20ss@127.0.0.1:{port}', f'127.0.0.1:{port}']:
    label = pr.replace(str(port), 'PORT')
    try:
        r = requests.get('http://example.invalid/', proxies={'http': pr}, timeout=5)
        print(label, r.status_code, seen[-1])
    except Exception as e:
        print(label, 'EXC', type(e).__name__, str(e)[:120])

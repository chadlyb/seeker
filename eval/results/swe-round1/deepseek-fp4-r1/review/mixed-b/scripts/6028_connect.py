# Check Proxy-Authorization on CONNECT for HTTPS targets, env-var proxies, and quoted credentials.
import base64
import http.server
import os
import socketserver
import threading
import requests

seen = []


class H(http.server.BaseHTTPRequestHandler):
    def do_CONNECT(self):
        seen.append(('CONNECT', self.headers.get('Proxy-Authorization')))
        self.send_response(407)
        self.send_header('Content-Length', '0')
        self.end_headers()

    def do_GET(self):
        seen.append(('GET', self.headers.get('Proxy-Authorization')))
        self.send_response(200)
        self.send_header('Content-Length', '0')
        self.end_headers()

    def log_message(self, *a):
        pass


s = socketserver.ThreadingTCPServer(('127.0.0.1', 0), H)
port = s.server_address[1]
threading.Thread(target=s.serve_forever, daemon=True).start()
url = f'http://user:pass@127.0.0.1:{port}'


def run(label, fn):
    seen.clear()
    try:
        r = fn()
        res = r.status_code
    except Exception as e:
        res = type(e).__name__
    decoded = [(k, base64.b64decode(v.split()[1]).decode() if v else None) for k, v in seen]
    print(label, res, decoded)


run('https via proxy', lambda: requests.get('https://example.invalid/', proxies={'https': url}, timeout=5))
run('http via proxy', lambda: requests.get('http://example.invalid/', proxies={'http': url}, timeout=5))
run('quoted creds', lambda: requests.get('http://example.invalid/', proxies={'http': f'http://u%40x:p%3Aw@127.0.0.1:{port}'}, timeout=5))
run('user only', lambda: requests.get('http://example.invalid/', proxies={'http': f'http://user@127.0.0.1:{port}'}, timeout=5))
os.environ['HTTP_PROXY'] = url
run('env proxy', lambda: requests.get('http://example.invalid/', timeout=5))
del os.environ['HTTP_PROXY']
# Credentials must not reach the target through the request URL.
req = requests.Request('GET', 'http://example.invalid/').prepare()
sess = requests.Session()
ad = sess.get_adapter('http://example.invalid/')
print('request_url', ad.request_url(req, {'http': url}))
print('proxy_headers', ad.proxy_headers(url))

import socket,threading,requests
s=socket.socket();s.bind(('127.0.0.1',0));s.listen(1);port=s.getsockname()[1];got={}
def srv():
    c,_=s.accept();d=c.recv(4096);got['d']=d;c.sendall(b'HTTP/1.1 200 OK\r\nContent-Length: 0\r\nConnection: close\r\n\r\n');c.close()
threading.Thread(target=srv,daemon=True).start()
r=requests.get('http://example.org/',proxies={'http':'http://user:pa%%40ss@127.0.0.1:%d'%port},timeout=5)
print(r.status_code,[l for l in got['d'].split(b'\r\n') if l.lower().startswith((b'get',b'proxy'))])

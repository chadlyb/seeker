from requests.utils import prepend_scheme_if_needed as p, get_auth_from_url as g
import requests, urllib3, sys
print(sys.version.split()[0], urllib3.__version__)
for u in ['http://user:pass@proxy:8080','user:pass@proxy:8080','user:pass@proxy:8080/','user:p%40ss@proxy:8080','//user:pass@proxy:8080','user@proxy','proxy:8080','http://proxy:8080','socks5://u:p@h:1','user:pass@[::1]:8080','u:@h','https://u:p@h/p?q=1#f']:
    try:
        r=p(u,'http'); print(u,'->',r, g(r))
    except Exception as e: print(u,'EXC',repr(e))

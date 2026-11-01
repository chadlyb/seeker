python -c 'import requests,urllib3;print(requests.__file__,urllib3.__file__)'; cd /tmp; python -c 'import requests;print(requests.__file__)'
pip show requests 2>/dev/null | grep -iE 'version|location|editable'
grep -rln "doesn't provide the netloc with auth" /testbed /opt/miniconda3/envs/testbed/lib/python3.9/site-packages 2>/dev/null | head

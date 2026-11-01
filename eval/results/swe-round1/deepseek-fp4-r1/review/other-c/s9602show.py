import re, html
s = open('out/index.html').read()
for m in re.finditer(r'<dt class="sig[^>]*id="([^"]+)">(.*?)</dt>', s, re.S):
    t = re.sub(r'<a [^>]*href="#([^"]+)"[^>]*>(.*?)</a>', r'{\2}', m.group(2), flags=re.S)
    t = html.unescape(re.sub(r'<[^>]+>', '', t)).replace('\n', '')
    print(m.group(1), '::', t.replace('¶', '')[:150])
i = s.find('m1')
print(re.findall(r'id="m1">.{0,900}', s, re.S)[0][:900])

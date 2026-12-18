"""Build the local, single-file version using only the Python standard library."""
import base64, re
from pathlib import Path

root=Path(__file__).resolve().parent
def text(path):
    return (root/path).read_text()
def uri(path,kind):
    return 'data:'+kind+';base64,'+base64.b64encode((root/path).read_bytes()).decode()
page=text('public/index.html')
page=page.replace('<link rel="stylesheet" href="/style.css">','<style>'+text('public/style.css')+'</style>')
page=page.replace('/mark.svg',uri('public/mark.svg','image/svg+xml'))
page=re.sub(r'download href="/results/(\w+\.csv)"',lambda m:'download="'+m[1]+'" href="'+uri('results/'+m[1],'text/csv')+'"',page)
page=page.replace('href="/README.md" target="_blank"','href="'+uri('README.md','text/plain')+'" download="TideLife.md"')
source='\n'.join(text(p) for p in ('ecology.mjs','six.mjs','reef.mjs','public/atlas.mjs','public/app.mjs'))
page=re.sub(r'download href="/results/six/(\w+\.csv)"',lambda m:'download="six-'+m[1]+'" href="'+uri('results/six/'+m[1],'text/csv')+'"',page)
page=page.replace('href="/SIX.md" target="_blank"','href="'+uri('SIX.md','text/plain')+'" download="SIX.md"')
page=re.sub(r'download href="/results/(shoal-check|shoal|reef)/(\w+\.csv)"',lambda m:'download="'+m[1]+'-'+m[2]+'" href="'+uri('results/'+m[1]+'/'+m[2],'text/csv')+'"',page)
page=page.replace('href="/HGE.md" target="_blank"','href="'+uri('HGE.md','text/plain')+'" download="HGE.md"')
source=re.sub('^import .*?;$','',source,flags=re.M).replace('export function ','function ').replace('export const ','const ').replace('export class ','class ')
source=source.replace("fetch('/results/summary.json').then(r=>r.json())",'Promise.resolve('+text('results/summary.json')+')')
for name in ('actors','summary'):
    p='results/six/'+name+'.json'
    source=source.replace("fetch('/"+p+"').then(r=>r.json())",'Promise.resolve('+text(p)+')')
for p in ['reef/actors','reef/summary','shoal/summary','shoal-check/summary','shoal-check/trace']:
    p='results/'+p+'.json'
    source=source.replace("fetch('/"+p+"').then(r=>r.json())",'Promise.resolve('+text(p)+')')
assert 'import ' not in source and 'fetch(' not in source
page=page.replace('<script type="module" src="/app.mjs"></script>','<script type="module">'+source+'</script>')
(root/'TideLife.html').write_text(page)

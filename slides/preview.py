"""Draws slides as pictures, to check them. Needs playwright and Chrome.

  python slides/preview.py            all slides, to slides/out/preview
  python slides/preview.py cover rqs  only these
"""
import sys, os; HERE=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,HERE); import build as d
from playwright.sync_api import sync_playwright
JS='''()=>{document.querySelectorAll('x-connector').forEach(e=>{const g=k=>+e.getAttribute(k),s=getComputedStyle(e),w=parseFloat(s.borderTopWidth)||parseFloat(e.style.borderWidth),c=s.color;const n=document.createElementNS('http://www.w3.org/2000/svg','svg');n.setAttribute('style','position:absolute;left:0;top:0;overflow:visible;pointer-events:none');n.setAttribute('width',1920);n.setAttribute('height',1080);let x1=g('x1'),y1=g('y1'),x2=g('x2'),y2=g('y2');const h=e.getAttribute('head')!='none';const L=Math.hypot(x2-x1,y2-y1),ux=(x2-x1)/L,uy=(y2-y1)/L,a=w*3.2;const ex=h?x2-ux*a*.8:x2,ey=h?y2-uy*a*.8:y2;let p=`<line x1="${x1}" y1="${y1}" x2="${ex}" y2="${ey}" stroke="${c}" stroke-width="${w}"/>`;if(h)p+=`<polygon fill="${c}" points="${x2},${y2} ${x2-ux*a-uy*a*.5},${y2-uy*a+ux*a*.5} ${x2-ux*a+uy*a*.5},${y2-uy*a-ux*a*.5}"/>`;n.innerHTML=p;e.replaceWith(n)});
document.querySelectorAll('x-shape').forEach(e=>{const k=e.getAttribute('kind');if(k=='ellipse')e.style.borderRadius='50%';else e.style.clipPath='polygon(50% 0,100% 50%,50% 100%,0 50%)'})}'''
def page(body,bg="var(--bg)"): return f'<!doctype html><meta charset=utf-8><style>{d.CSS}*{{margin:0}}h2{{position:absolute;left:128px;top:96px}}.in{{animation:none}}x-shape,x-connector{{display:block}}body{{margin:0;width:1920px;height:1080px;position:relative}}section{{position:absolute;inset:0;background:{bg}}}aside{{display:none}}</style>{body}'
def run(items,out,scale=.5,clip=None,pdf=False,bg="var(--bg)"):
    with sync_playwright() as p:
        b=p.chromium.launch(channel='chrome',args=['--no-sandbox']); pg=b.new_page(viewport={'width':1920,'height':1080},device_scale_factor=scale)
        for n,body in items:
            pg.set_content(page(body,bg)); pg.evaluate(JS); pg.wait_for_timeout(60); c=clip(pg) if callable(clip) else None
            pg.screenshot(path=f'{out}/{n}.png',**({'clip':c} if c else {}))
            if pdf: 
                pg.evaluate(f"()=>{{const s=document.querySelector('section'),w=document.createElement('div');w.style.cssText='position:absolute;left:0;top:0;overflow:hidden;width:{c['width']}px;height:{c['height']}px';s.parentNode.insertBefore(w,s);w.appendChild(s);s.style.inset='auto';s.style.left='-{c['x']}px';s.style.top='-{c['y']}px';s.style.width='1920px';s.style.height='1080px';for(const e of [document.body,document.documentElement])e.style.cssText+=';width:{c['width']}px;height:{c['height']}px;overflow:hidden;margin:0'}}"); pg.pdf(path=f'{out}/{n}.pdf',width=f"{c['width']}px",height=f"{c['height']}px",print_background=True,page_ranges='1')
        b.close()
if __name__=="__main__":
    out=HERE+'/out/preview'; os.makedirs(out,exist_ok=True); want=sys.argv[1:]
    run([(i,s.replace('%NOTE%','')) for i,s in d.S if not want or i in want],out)

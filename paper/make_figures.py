"""Draws the figures of Section 3 from the diagrams of the slides. Needs playwright and Chrome.

  python paper/make_figures.py
"""
import sys, os; HERE=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,HERE+"/../slides"); import preview as r, build as d
F=[("fig_3_1_whole_model",d.d_overview()),("fig_3_2_features",d.d_features()),("fig_3_3_merge",d.d_merge()),("fig_3_4_gates",d.d_gates()),("fig_3_5_levels",d.d_levels()),("fig_3_6_input",d.d_input()),("fig_3_7_placeholder",d.d_placeholder()),("fig_3_8_attention",d.d_reading()),("fig_3_9_producing_text",d.d_strategies()),("fig_3_10_training",d.d_learning()),("fig_3_11_new_label",d.d_newlabel()),("fig_3_12_mixing",d.d_mixing())]
def clip(pg):
    b=pg.evaluate("()=>{let a=[1e9,1e9,0,0];document.querySelectorAll('section *').forEach(e=>{if(e.closest('svg')&&e.tagName!='line'&&e.tagName!='polygon')return;const q=e.getBoundingClientRect();if(!q.width&&!q.height)return;a=[Math.min(a[0],q.left),Math.min(a[1],q.top),Math.max(a[2],q.right),Math.max(a[3],q.bottom)]});return a}")
    p=14; x,y=int(b[0]-p),int(b[1]-p); R=int(b[2]+p); R=1806 if 1806<R<1900 and pg.evaluate("()=>document.body.innerText.includes('Example positions')||document.body.innerText.includes('Japanese')") else R; return {'x':x,'y':y,'width':R-x,'height':int(b[3]+p)-y}
r.run([(n,f'<section>{b}</section>') for n,b in F],HERE+'/figures',scale=2,clip=clip,pdf=True,bg='#ffffff')

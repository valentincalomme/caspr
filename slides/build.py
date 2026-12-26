"""Writes the slides of the storyline deck to slides/out/project. diagrams.py draws, notes.py holds the speaker notes.

  python slides/build.py
"""
import json, os, sys, html
HERE=os.path.dirname(os.path.abspath(__file__)); R=HERE+"/out/project"; NOTES={}
exec(open(HERE+"/notes.py").read())
CSS=''':root {--bg:#F5F8FC;--card:#FDFEFF;--ink:#1A2238;--grey:#535D75;--line:#C6CFDD;--soft:#E6EBF3;--input:#1F63B0;--input-t:#DBE8F8;--q:#6A48B5;--q-t:#E7E0F7;--a:#0F7672;--a-t:#D5EEEB;--f:#B8206A;--f-t:#FADDEB;--pale:#F5F8FC}
body {font-family:"Public Sans", Arial, sans-serif;line-height:1.3}
section {padding:96px 128px 160px;background:var(--bg);color:var(--ink)}
h2 {font-size:58px;line-height:1.1;font-weight:700}
h3 {font-size:34px;line-height:1.2;font-weight:700}
p {font-size:28px;line-height:1.3}
.dark {background:var(--ink);color:var(--pale)}
.card {position:absolute;box-sizing:border-box;background:var(--card);border:2px solid var(--line);border-radius:16px;padding:32px 36px;display:flex;flex-direction:column;justify-content:center;gap:10px}
.lead {border:5px solid var(--ink)}
.card .sub {color:var(--grey)}
.small {font-size:24px;color:var(--grey)}
.role {font-size:28px;font-weight:600;color:var(--f)}
@keyframes arrive {from {opacity:0} to {opacity:1}}
.in {animation:arrive .5s ease-out both}
table.tall td {padding:31px 26px} table {font-size:32px;width:1664px} td, th {padding:23px 26px;text-align:left}
'''
C=dict(input=("--input","--input-t"),q=("--q","--q-t"),a=("--a","--a-t"),f=("--f","--f-t"),ink=("--ink","--soft"),grey=("--grey","--soft"))
def P(x,y,w,t,cls="",st="",h=None,tag="p"): return f'<{tag} class="{cls}" style="position:absolute;left:{x}px;top:{y}px;width:{w}px;{f"height:{h}px;align-content:center;" if h else ""}{st}">{t}</{tag}>'
def chip(x,y,w,h,k,v,c="f",fs=28,split=.5,id=None,frag="",dark=False):
    a,b=C[c]; l=round(w*split); base=f"position:absolute;top:0px;height:{h}px;align-content:center;text-align:center;font-size:{fs}px;font-weight:600;"
    if dark: a,b="--pale","--line"
    kc="var(--ink)" if dark else "var(--pale)"
    return f'<div data-group{f" id={chr(34)}{id}{chr(34)}" if id else ""}{f" class={chr(34)}{frag}{chr(34)}" if frag else ""} style="position:absolute;left:{x}px;top:{y}px;width:{w}px;height:{h}px"><p style="{base}left:0px;width:{l}px;background:var({a});color:{kc};border-radius:16px 0 0 16px">{k}</p><p style="{base}left:{l}px;width:{w-l}px;background:var({b});color:var(--ink);border-radius:0 16px 16px 0">{v}</p></div>'
def card(x,y,w,h,t,s="",cls="",st="",frag=""): return f'<div class="card {cls} {frag}" style="left:{x}px;top:{y}px;width:{w}px;height:{h}px;{st}"><h3>{t}</h3>{f"<p class={chr(34)}sub{chr(34)}>{s}</p>" if s else ""}</div>'
def fill(x,y,w,h,t,c,fs=34,solid=True,st="",cls=""):
    a,b=C[c]; return f'<p class="{cls}" style="position:absolute;left:{x}px;top:{y}px;width:{w}px;height:{h}px;box-sizing:border-box;padding:0 20px;align-content:center;text-align:center;font-size:{fs}px;font-weight:700;border-radius:16px;background:var({a if solid else b});color:var({"--pale" if solid else "--ink"});{st}">{t}</p>'
def line(x1,y1,x2,y2,head="end",c="--grey",w=4,extra="",cls=""): return f'<x-connector class="{cls}" x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" head="{head}" {extra} style="color:var({c});border-width:{w}px"></x-connector>'
SEC=["Why","Evidence","Tokens","Model","Next"]; S=[]
exec(open(HERE+"/diagrams.py").read())
def nav(sec):
    o=""
    for i,n in enumerate(SEC):
        x=128+i*339; on=i==sec
        o+=f'<div style="position:absolute;left:{x}px;top:972px;width:308px;height:6px;background:var({"--ink" if i<=sec else "--line"})"></div>'+P(x,988,300,f"{i+1}&nbsp; {n}","small",f'color:var({"--ink" if on else "--grey"});font-weight:{700 if on else 400}')
    return o
def slide(id,sec,title,body,tr="fade"): S.append((id,f'<section id="{id}" data-transition="{tr}">\n<h2>{title}</h2>\n{body}\n{nav(sec)}\n%NOTE%</section>\n'))
def divider(id,n,name,st): 
    S.append((id,f'<section id="{id}" class="dark" data-transition="fade">\n'+chip(128,300,560,110,f"Part {n}",name,dark=True,fs=34)+f'\n<h2 style="position:absolute;left:128px;top:480px;width:1660px;font-size:112px;line-height:1.1">{st}</h2>\n%NOTE%</section>\n'))
# ---- cover
S.append(("cover",'<section id="cover" class="dark" data-transition="fade">\n<h1 style="position:absolute;left:128px;top:150px;width:900px;font-size:180px;line-height:1;font-weight:700">CASPr</h1>\n'
 +P(128,372,860,"Telling small language models what we already know","","font-size:58px;line-height:1.2;font-weight:600")
 +P(128,836,800,"Character-Attentive Structured Projections<br>Master’s thesis, Valentin","","font-size:28px;color:var(--line)")
 +line(1482,280,1482,470,"none","--line",4)+line(1482,580,1482,770,"none","--line",4)
 +chip(1172,170,620,110,"family","germanic","f",34,frag="in")+chip(1172,470,620,110,"language","dutch",dark=True,fs=34)+chip(1172,770,620,110,"language","german","f",34,frag="in")
 +P(1506,352,286,"has_property","","font-size:28px;color:var(--line)")+P(1506,652,286,"similar_to","","font-size:28px;color:var(--line)")+'\n%NOTE%</section>\n'))
# ---- 1 why
b=""
for i,(l,r) in enumerate([("French","Improved"),("Dutch","No change"),("German","No change")]):
    y=240+i*230; lead="lead" if i==0 else ""
    b+=card(128,y,340,190,l,"Chatbot",lead)+card(569,y,340,190,"Own data","Collected again",lead)+card(1010,y,340,190,"Own model","Trained again",lead)
    b+=fill(1451,y,341,190,r,"ink" if i==0 else "grey",solid=i==0)
    for x in (468,909,1350): b+=line(x+8,y+95,x+93,y+95)
slide("story",0,"Better French did nothing for Dutch or German",b)
b=""
for x,y,w,l in ((128,250,"facture","French"),(128,680,"factuur","Dutch"),(1352,250,"invoice","English"),(1352,680,"Rechnung","German")):
    b+=card(x,y,440,220,w,l,"","align-items:center;text-align:center")
    b+=line(568 if x<500 else 1352, y+110, 760 if x<500 else 1160, 500 if y<400 else 650,"none","--f")
b+=chip(610,500,700,150,"concept","invoice","f",34)
slide("concept",0,"A multilingual speaker learns a concept once",b)
def num(x,n,t,src): return f'<div class="card" style="left:{x}px;top:240px;width:808px;height:410px;gap:14px;padding:36px 48px"><p style="font-size:112px;line-height:1;font-weight:700">{n}</p><p style="font-size:34px">{t}</p><p class="small">{src}</p></div>'
b=num(128,"15 trillion","tokens of text were used to pretrain the Llama&nbsp;3 models","Grattafiori et al. (2024)")+num(984,"46.8%","of new facts taught in English were recalled in French, the best result","Lasik et al. (2026), models up to 8B parameters")
b+=fill(128,698,1664,200,"How languages relate is never stated.<br>The model has to find it in the text.","ink",st="line-height:1.4")
slide("scale",0,"Large models share knowledge through scale",b)
b=""
for i,(t,s) in enumerate([("Curating data","Every dataset has to be checked"),("Judging output","Rich evaluation is many small judgments"),("Keeping data local","Privacy rules often exclude external services"),("Solving niche tasks","Not every task is about writing text")]):
    y=240+i*170; b+=card(128,y,760,146,t,s)+line(896,y+73,1088,570 if i in(1,2) else (540 if i==0 else 600),"end")
b+='<div class="card" style="left:1100px;top:240px;width:692px;height:656px;background:var(--ink);border-color:var(--ink);color:var(--pale);padding:56px;gap:28px"><h3 style="font-size:58px;line-height:1.15">A small model</h3><p style="font-size:34px">General enough for many tasks</p><p style="font-size:34px">Small enough to run locally</p><p style="font-size:34px">Simple enough to tune on your own data</p><p style="font-size:34px;font-weight:700">What it cannot discover, it has to be told.</p></div>'
slide("need",0,"Many tasks call for small, tunable models",b)
b=P(468,226,560,"What we know","","font-weight:700")+P(1172,226,620,"What a model often gets (example)","","font-weight:700")
for i,(n,c,k,g,s) in enumerate([("Input","input","“a” is a vowel","64","A number for “a”"),("Task","q","This sentence is the premise","[SEP]","A separator between two texts"),("Answer","a","Dutch is related to German","7","A number for Dutch")]):
    y=282+i*212; b+=fill(128,y,292,188,n,c)+card(468,y,600,188,k)+line(1076,y+94,1164,y+94)+f'<div class="card" style="left:1172px;top:{y}px;width:620px;height:188px;background:var(--soft)"><h3>{g}</h3><p class="sub">{s}</p></div>'
slide("lost",0,"What we know gets lost in three places",b)
# ---- 2 evidence
divider("part2",2,"Evidence","Does it help to tell a model what we know?")
def groups(gs,scale,bw,names,axis,H=440):
    n=len(gs); gap=48; W=(1664-gap*(n-1))//n
    o=P(128,196,900,axis,"small")
    o+=f'<div style="position:absolute;left:1040px;top:196px;width:752px;height:36px;display:flex;gap:40px;justify-content:flex-end;align-items:center">'+"".join(f'<div style="display:flex;gap:14px;align-items:center"><div style="width:28px;height:28px;border-radius:6px;background:var({c})"></div><p style="font-size:24px;white-space:nowrap">{t}</p></div>' for t,c in names)+'</div>'
    for i,(lab,sub,v1,v2,gain) in enumerate(gs):
        x=128+i*(W+gap)
        o+=f'<div style="position:absolute;left:{x}px;top:250px;width:{W}px;height:{H+50}px;display:flex;gap:28px;justify-content:center;align-items:flex-end;border-bottom:4px solid var(--ink)">'
        for v,c in ((v1,"--line"),(v2,"--f")): o+=f'<div style="width:{bw}px;display:flex;flex-direction:column;gap:8px"><p style="text-align:center;font-weight:700">{v:.1f}</p><div style="width:{bw}px;height:{round(v*scale)}px;background:var({c});border-radius:10px 10px 0 0"></div></div>'
        o+='</div>'+P(x,760,W,lab,"","text-align:center;font-size:34px;font-weight:700")+P(x,808,W,sub,"","text-align:center;color:var(--grey)")+P(x,856,W,gain,"","text-align:center;font-size:34px;font-weight:700;color:var(--f)")
    return o
slide("scarce",1,"Knowledge pays off when examples are scarce",groups([("All training data","SNLI test set",88.0,88.6,"+0.6 points"),("About 4,000 examples","0.8% of the training data",62.4,72.6,"+10.2 points"),("Word knowledge test","Simple lexical inferences",65.6,83.5,"+17.9 points")],4.9,170,[("Without word relations","--line"),("With word relations","--f")],"Accuracy in %, language inference. Chen et al. (2018)"),"push")
slide("newlang",1,"Declared features carry over to new languages",groups([("Languages with training data","Hardly any difference",87.1,87.3,"+0.2 points"),("Languages without training data","Only declared features transfer",9.0,36.5,"+27.5 points")],4.9,240,[("Learned embedding","--line"),("Declared features","--f")],"Labeled attachment score, parsing. Üstün et al. (2020)"))
b=""
for x,h,s,new in ((128,"With known relatives","What it learned about German can help with Dutch","dutch"),(984,"Without known relatives","No language it knows is related to Basque","basque")):
    yes=new=="dutch"
    b+=f'<div class="card {"lead" if yes else ""}" style="left:{x}px;top:240px;width:808px;height:656px;justify-content:space-between"><h3 style="text-align:center">{h}</h3><p style="text-align:center">{s}</p></div>'
    if yes: b+=line(x+404,470,x+205,650,"none","--f",5)+line(x+404,470,x+603,650,"none","--f",5)+P(x+36,546,260,"similar_to","role","text-align:center")+P(x+512,546,260,"similar_to","role","text-align:center")
    b+=chip(x+154,360,500,110,"language",new,"ink",fs=34)
    b+=chip(x+36,650,350,100,"language","german","f" if yes else "grey")+chip(x+422,650,350,100,"language","english","f" if yes else "grey")
slide("relate",1,"Features help by linking new to known",b)
F='<b style="color:var(--f)">Features</b>'
rows=[("Sennrich and Haddow (2016), translation",F,"",""),("Schema Prompt (2022), 30 tasks","Names","Names","Text"),("Prototypical networks (2017), images","","",F),("Pappas et al. (2020), language modeling",F,"",F),("GLiNER2 (2025), extraction","","Text","Text")]
b='<table style="position:absolute;left:128px;top:240px;width:1664px"><tr style="background:var(--ink)"><th style="width:46%;color:var(--pale)">Approach</th><th style="width:18%;color:var(--pale)">Input</th><th style="width:18%;color:var(--pale)">Task</th><th style="width:18%;color:var(--pale)">Answer</th></tr>'+"".join("<tr>"+"".join(f"<td>{c or '<span style=color:var(--grey)>None</span>'}</td>" for c in r)+"</tr>" for r in rows)+f'<tr style="background:var(--f-t)"><td><b>CASPr</b></td><td>{F}</td><td>{F}</td><td>{F}</td></tr></table>'+P(128,186,1664,"What each approach describes explicitly, and in which form","small")
b=b.replace("<span style=color:var(--grey)>",'<span style="color:var(--grey)">')
slide("gap",1,"No approach we found uses features for all three",b)
# ---- 3 design
divider("part3",3,"Tokens","In CASPr,<br>everything is a token")
b=""
for i,(n,c,k,v,s,r) in enumerate([("Input","input","segment","text","This text is in Dutch","has_property"),("Task","q","task","language","Dutch is a likely answer","expects"),("Answer","a","language","dutch","The answer is Dutch","is the label")]):
    x=128+i*568; b+=f'<div class="card" style="left:{x}px;top:240px;width:528px;height:330px;justify-content:space-between;padding:32px"><h3 style="text-align:center;color:var({C[c][0]})">{n}</h3><p style="text-align:center">{s}</p></div>'+chip(x+44,345,440,110,k,v,c)
    b+=line(960+(i-1)*200,756,x+264,582,"end","--f",5)+P((400,984,1345)[i],(692,650,692)[i],300,r,"role")
b+=chip(610,756,700,140,"language","dutch","ink",34,id="dutch")
slide("form",2,"Input, task, and answer share one form",b,"magic")
slide("features",2,"Features link a token to other tokens",d_features())
slide("steps",2,"A token and its features are averaged",d_merge(),"push")
b=P(128,196,700,"Example with invented numbers","small")+P(924,190,424,"From the key","","text-align:center;font-weight:700")+P(1368,190,424,"From the value","","text-align:center;font-weight:700")
for i,(t,s,v,c) in enumerate([("Dutch itself","language:dutch, times its shares",(.8,0,.03,.08),"ink"),("+ Family","has_property family:germanic, times its shares",(0,.33,.4,.2),"f"),("+ Similar languages","similar_to german and english, times their shares",(.1,0,.26,.04),"f"),("= Dutch","Added up, after a tanh",(.72,.32,.6,.31),"ink")]):
    y=244+i*166; last=i==3; fr="fragment" if i else ""
    b+=f'<div class="{fr}" style="position:absolute;left:128px;top:{y}px;width:1664px;height:148px">'+f'<div class="card {"lead" if last else ""}" style="left:0px;top:0px;width:756px;height:148px;padding:20px 32px"><h3>{t}</h3><p class="sub">{s}</p></div>'
    for j,n in enumerate(v):
        base=(184,32,106) if c=="f" else (26,34,56); tt=.10+.9*n; mix="#%02X%02X%02X"%tuple(round(240+(a-240)*tt) for a in base)
        b+=f'<p style="position:absolute;left:{796+j*222}px;top:0px;width:202px;height:148px;align-content:center;text-align:center;font-size:34px;font-weight:700;border-radius:16px;background:{mix};color:var({"--pale" if n>=(.6 if c=="f" else .5) else "--ink"})">{n:.2f}</p>'
    b+='</div>'
slide("example",2,"An example: the vector of Dutch",b)
slide("gates",2,"Gates depend on the kind of link",d_gates())
slide("levels",2,"Features can have features of their own",d_levels())
divider("part4",4,"Model","From a text<br>to an answer")
slide("overview",3,"The text is read once, for every task",d_overview())
slide("input",3,"The input is text plus what we know about it",d_input(),"push")
slide("positions",3,"Start and end say how tokens relate",d_positions())
slide("placeholder",3,"One template stands for many sentences",d_placeholder())
slide("question",3,"A task is a token placed on the text",d_question(),"push")
slide("reading",3,"The task reads what it needs",d_reading())
b='<div class="card" style="left:128px;top:240px;width:1060px;height:656px;justify-content:flex-end;padding:24px 32px"><p class="small">Example positions</p></div>'
def dot(x,y,r,c,kind="ellipse"): return f'<x-shape kind="{kind}" style="position:absolute;left:{x-r}px;top:{y-r}px;width:{2*r}px;height:{2*r}px;background:var({c})"></x-shape>'
px,py=520,500
for n,x,y in (("Dutch",640,430),("German",780,560),("English",560,730),("French",300,350),("Japanese",1000,790)):
    near=n=="Dutch"; dx,dy=x-px,y-py; L=(dx*dx+dy*dy)**.5; b+=line(round(px+dx*34/L),round(py+dy*34/L),round(x-dx*22/L),round(y-dy*22/L),"none","--a" if near else "--line",8 if near else 3)
    b+=dot(x,y,18,"--a")+P(x+30,y-20,200,n,"",f"font-weight:{700 if near else 400}")
b+=dot(px,py,28,"--q","diamond")+P(px-240,py-20,200,"Projection","","text-align:right;font-weight:700;color:var(--q)")
for i,(t,s) in enumerate([("Projection","What the task found in the text"),("Candidates","Placed by their own features"),("Answer","The candidate that lies nearest")]): b+=card(1236,240+i*228,556,200,t,s,"lead" if i==2 else "")
slide("nearest",3,"The nearest answer wins",b,"push")
slide("learning",3,"Training brings the right answer closer",d_learning())
slide("newlabel",3,"A new label has a place before any example",d_newlabel())
rows=[("Classification","The whole text","Labels"),("Tagging","Each word or character","Labels"),("Comparing two texts","Both texts","Labels"),("Extraction","The whole text","Positions in the text"),("Producing text","Right after the text","Characters")]
b='<table class="tall" style="position:absolute;left:128px;top:240px;width:1664px;font-size:34px"><tr style="background:var(--ink)">'+"".join(f'<th style="width:{w}%;color:var(--pale);padding:31px 26px">{t}</th>' for t,w in (("Kind of task",34),("Placed on",36),("Compared with",30)))+"</tr>"+"".join(f'<tr><td><b>{a}</b></td><td style="color:var(--q)">{q}</td><td style="color:var(--a)">{c}</td></tr>' for a,q,c in rows)+"</table>"
b=b.replace("<td","<td data-x").replace("<td data-x","<td")
slide("tasks",3,"One mechanism covers five kinds of task",b)
b=""
for i,(k,v,o) in enumerate([("number","plural","houses"),("language","french","maison")]):
    y=240+i*176; b+=fill(128,y,340,140,"house","input",solid=False)+line(476,y+70,560,y+70)+P(572,y+48,130,"expects","role")+chip(712,y,560,140,k,v,"f",34)+line(1280,y+70,1364,y+70)+fill(1372,y,420,140,o,"a",solid=False)
b+=P(128,632,1664,"For example, character by character","h","font-size:34px;font-weight:700")
for i,ch in enumerate(["m","a","i","s","o","n","End"]):
    x=128+i*242; b+=f'<p class="in" style="animation-delay:{i*.08:.2f}s;position:absolute;left:{x}px;top:712px;width:212px;height:170px;align-content:center;text-align:center;font-size:{58 if len(ch)==1 else 34}px;font-weight:700;border-radius:16px;background:var({"--a-t" if len(ch)==1 else "--a"});color:var({"--ink" if len(ch)==1 else "--pale"})">{ch}</p>'
slide("produce",3,"The task also says what to produce",b,"push")
slide("strategies",3,"The same model can produce text in three ways",d_strategies())
b=fill(128,460,380,220,"chat","input",58,False)
for y,l,o in ((250,"french","cat"),(700,"english","conversation")): b+=line(516,570,664,y+95)+chip(676,y,520,190,"language",l,"f",34)+line(1204,y+95,1260,y+95)+chip(1272,y,520,190,"concept",o,"a",34)
b+=P(676,196,520,"Declared about the text","","font-weight:700")+P(1272,196,520,"Intended answer","","font-weight:700")+P(676,548,1116,"Same text, same model, no retraining","","font-size:34px;font-weight:700")
slide("steer",3,"Changing a feature can change the answer",b)
b=P(128,196,1664,"Points gained by adding features. Design check on made-up data, labels seen in training","small")
b+='<div style="position:absolute;left:128px;top:250px;width:1664px;height:560px;display:flex;justify-content:space-around;align-items:flex-end;border-bottom:4px solid var(--ink)">'+"".join(f'<div style="width:280px;display:flex;flex-direction:column;gap:12px"><p style="text-align:center;font-size:58px;font-weight:700;line-height:1.1">{"+" if v else ""}{v}</p><div style="width:280px;height:{max(v*27,4)}px;background:var(--f);border-radius:10px 10px 0 0"></div></div>' for v in (17,7,1,0))+"</div>"
b+="".join(P(128+i*416,832,416,t,"","text-align:center;font-size:34px;font-weight:700") for i,t in enumerate(("1 example","3 examples","10 examples","100 examples")))
slide("mixing",3,"Training time goes to what still changes",d_mixing())
slide("check",3,"Features matter most with few examples",b)
# ---- 4 next
divider("part5",5,"Next","From a design to evidence")
b=""
for i,(t,s) in enumerate([("Explicitness","Do features save data and compute?<br>Compare the model with and without them."),("Sharing","Do tasks and languages help each other?<br>Train them alone, together, and all but one."),("Adaptation","How much data does something new need?<br>Start from zero examples and add more."),("Steering","Do predictions follow the declared features?<br>Give correct hints, wrong hints, and none.")]):
    x=128+(i%2)*856; y=240+(i//2)*340; b+=f'<div class="card {"lead" if i==0 else ""}" style="left:{x}px;top:{y}px;width:808px;height:316px;padding:36px 44px;gap:16px"><p style="font-size:58px;font-weight:700;line-height:1">{i+1}</p><h3>{t}</h3><p class="sub">{s}</p></div>'
slide("rqs",4,"Four questions test the claim",b)
b='<section id="next" class="dark" data-transition="fade">\n<h2>Next: a pilot, then four experiments</h2>\n'
for i,(t,s) in enumerate([("Pilot","Check that the smallest model can learn language inference"),("Choose the merge","Compare ours with a standard graph network on real tasks"),("Experiments","Start with explicitness and reuse its setup for the others"),("Write up","Setup, results, and conclusions")]):
    x=128+i*428; b+=f'<div class="card {"lead" if i==0 else ""}" style="left:{x}px;top:260px;width:380px;height:400px;justify-content:flex-start;background:var(--pale);color:var(--ink);border-color:var({"--f" if i==0 else "--pale"});padding:36px 32px;gap:18px"><p style="font-size:58px;font-weight:700;line-height:1">{i+1}</p><h3>{t}</h3><p class="sub">{s}</p></div>'
    if i<3: b+=line(x+384,460,x+424,460,"end","--line")
b+=P(128,768,1664,"Explicitness over scale","","font-size:112px;font-weight:700;line-height:1.1")+"\n%NOTE%</section>\n"
S.append(("next",b))
if __name__=="__main__":
    os.makedirs(R+"/slides",exist_ok=True)
    for i,s in S: open(f"{R}/slides/{i}.html","w").write(s.replace("%NOTE%",f"<aside>{html.escape(NOTES[i],quote=False)}</aside>\n" if i in NOTES else ""))
    open(f"{R}/deck.css","w").write(CSS)
    json.dump({"v":5,"createdOnFiles":{"v":1,"at":"2026-12-25T06:05:00Z"},"lists":"css","format":{"v":1,"shared":["project/deck.css"]},"title":"CASPr storyline","cover":"cover","order":[i for i,_ in S],"sections":{"s1":{"description":"Why small models should be told what we know","start":"cover"},"s2":{"description":"What earlier work shows about explicit knowledge","start":"part2"},"s3":{"description":"How a token and its features become one vector","start":"part3"},"s4":{"description":"How the model reads a text and answers a task","start":"part4"},"s5":{"description":"How the claim is tested","start":"part5"}},"faces":{"public-sans":{"family":"Public Sans","href":"https://fonts.googleapis.com/css2?family=Public+Sans:wght@400;600;700&display=swap"}},"designSystems":[]},open(f"{R}/deck.json","w"),indent=1)
    print(len(S),[i for i,_ in S])

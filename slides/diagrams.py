# Diagrams of CASPr. Every function returns the body of a slide; the same body is rendered as a figure for the thesis.
BASE={"f":(184,32,106),"ink":(26,34,56),"q":(106,72,181),"input":(31,99,176),"a":(15,118,114)}
def shade(v,c): t=.10+.90*max(0,min(1,v)); return "#%02X%02X%02X"%tuple(round(243+(a-243)*t) for a in BASE[c])
def cells(x,y,vals,s=44,c="f",gap=6,h=None,nums=False,fs=28):
    o=""
    for i,v in enumerate(vals):
        st=f"position:absolute;left:{x+i*(s+gap)}px;top:{y}px;width:{s}px;height:{h or s}px;border-radius:10px;background:{shade(v,c)}"
        o+=f'<p style="{st};align-content:center;text-align:center;font-size:{fs}px;font-weight:700;color:var({"--pale" if v>=.6 or (c=="ink" and v>=.5) else "--ink"})">{v:.2f}</p>' if nums else f'<div style="{st}"></div>'
    return o
def node(x,y,w,h,t,s="",c=None,st="",cls=""):
    col=f"background:var({C[c][0]});border-color:var({C[c][0]});color:var(--pale);" if c else ""
    return f'<div class="card {cls}" style="left:{x}px;top:{y}px;width:{w}px;height:{h}px;align-items:center;text-align:center;padding:14px;{col}{st}"><h3>{t}</h3>{f"<p {chr(34).join(["style=","color:inherit",""]) if c else "class="+chr(34)+"sub"+chr(34)}>{s}</p>" if s else ""}</div>'
def ctr(x,y,w,t,st="",cls=""): return P(x,y,w,t,cls,"text-align:center;"+st)
def letters(x,y,step,w,h,fs=58,txt="a dog runs"): return "".join(f'<p style="position:absolute;left:{x+i*step}px;top:{y}px;width:{w}px;height:{h}px;align-content:center;text-align:center;font-size:{fs}px;font-weight:600;border-radius:{12 if w<80 else 16}px;background:var(--input-t)">{ch if ch!=" " else "&nbsp;"}</p>' for i,ch in enumerate(txt))
def ball(x,y,r,c,kind="ellipse"): return f'<x-shape kind="{kind}" style="position:absolute;left:{x-r}px;top:{y-r}px;width:{2*r}px;height:{2*r}px;background:var({c})"></x-shape>'
def ring(x,y,r,c="--a"): return f'<div style="position:absolute;box-sizing:border-box;left:{x-r}px;top:{y-r}px;width:{2*r}px;height:{2*r}px;border-radius:{r}px;border:3px solid var({c})"></div>'
import re
def grp(x,y,w,h,body): # one click in the show: children keep their place
    b=re.sub(r"left:(-?\d+)px;top:(-?\d+)px",lambda m:f"left:{int(m[1])-x}px;top:{int(m[2])-y}px",body)
    b=re.sub(r'x1="(-?\d+)" y1="(-?\d+)" x2="(-?\d+)" y2="(-?\d+)"',lambda m:f'x1="{int(m[1])-x}" y1="{int(m[2])-y}" x2="{int(m[3])-x}" y2="{int(m[4])-y}"',b)
    return f'<div class="fragment" style="position:absolute;left:{x}px;top:{y}px;width:{w}px;height:{h}px">{b}</div>'
def d_overview():
    R=[240,474,708]; H=188; mid=[r+H//2 for r in R]
    def box(t,c,r): return f'<div class="card" style="left:128px;top:{r}px;width:440px;height:{H}px;justify-content:flex-start;padding:12px 22px;border:3px solid var({C[c][0]})"><h3 style="color:var({C[c][0]})">{t}</h3></div>'
    import random; g=random.Random(4)
    one=box("Input","input",R[0])+letters(152,R[0]+62,40,36,50,28)+chip(232,R[0]+122,250,50,"segment","word","input",24)+line(573,mid[0],619,mid[0])+node(624,240,200,656,"Merge","One function<br>for every token","ink")
    one+=line(829,mid[0],875,mid[0])+node(880,R[0],260,H,"Encoder","Reads the<br>text once")+line(1145,mid[0],1191,mid[0])+f'<div class="card" style="left:1196px;top:{R[0]}px;width:284px;height:{H}px;justify-content:flex-start;align-items:center;padding:12px"><h3>Encoded text</h3></div>'
    for j in range(3): one+=cells(1219,R[0]+66+j*36,[g.random()*.8+.1 for _ in range(10)],s=18,c="input",gap=6,h=30)
    one+=P(1520,mid[0]-20,272,"Once per text","","color:var(--grey);font-weight:600")
    two=box("Task","q",R[1])+chip(152,R[1]+62,392,54,"task","word_class","q",24)+P(152,R[1]+128,392,"Placed on “dog”","","color:var(--grey)")+line(573,mid[1],619,mid[1])+line(829,mid[1],1191,mid[1])+ctr(829,mid[1]-46,362,"task vector")
    two+=line(1338,R[0]+H+4,1338,R[1]-4)+node(1196,R[1],284,H,"Attention","The task reads<br>the text")+P(1520,mid[1]-20,272,"Once per task","","color:var(--grey);font-weight:600")
    three=box("Candidates","a",R[2])+chip(152,R[2]+62,190,54,"class","noun","a",24)+chip(354,R[2]+62,190,54,"class","verb","a",24)+P(152,R[2]+128,392,"With their features","","color:var(--grey)")+line(573,mid[2],619,mid[2])+line(829,mid[2],1191,mid[2])+ctr(829,mid[2]-46,362,"candidate vectors")
    three+=line(1338,R[1]+H+4,1338,R[2]-4)+P(1360,R[1]+H+4,200,"projection")+node(1196,R[2],284,H,"Distance","The nearest<br>candidate wins")+line(1485,mid[2],1531,mid[2])+ctr(1536,R[2]+4,256,"Answer","font-size:34px;font-weight:700;color:var(--a)")+chip(1536,mid[2]-42,256,84,"class","noun","a",28)
    return one+grp(128,430,1664,234,two)+grp(128,665,1664,231,three)
def d_features():
    o=""
    for x,y,k,v,r in ((128,260,"family","germanic","has_property"),(1272,260,"script","latin","has_property"),(128,766,"language","german","similar_to"),(1272,766,"language","english","similar_to")):
        top=y<500; o+=line(388 if x<500 else 1532,y+(110 if top else 0),760 if x<500 else 1160,506 if top else 636,"none","--f",5)+chip(x,y,520,110,k,v,"f",frag="in")+P(x+(0 if x<500 else 300),y+(124 if top else -52),220,r,"role","text-align:"+("left" if x<500 else "right"))
    return o+chip(610,500,700,140,"language","dutch","ink",34,id="dutch")
def d_merge():
    X=[500,766,1032,1298,1598]; o=""
    for x,w,t in ((128,340,"Token and features"),(X[0]-33,260,"Vectors"),(X[1]-33,260,"Average"),(X[2]-33,260,"Shares"),(X[3]-33,260,"Used"),(X[4]-33,227,"Final vector")): o+=(P(x,232,w,t,"","font-weight:700") if x==128 else ctr(x,232,w,t,"font-weight:700"))
    for y,h in ((404,154),(582,250)): o+=f'<div style="position:absolute;left:128px;top:{y}px;width:1384px;height:{h}px;border-radius:16px;background:#FCEFF5"></div>'
    o+=chip(148,292,320,70,"language","dutch","ink")+cells(X[0],305,(1,0,.6,.2),c="ink")+line(702,327,952,327,"none")+cells(X[2],305,(.8,.33,.06,.4),c="ink")+cells(X[3],305,(.8,0,.03,.08),c="ink")
    o+=P(148,414,300,"has_property","role")+chip(148,460,320,70,"family","germanic")+cells(X[0],473,(0,1,.8,.4))+line(702,495,756,495)+cells(X[1],473,(0,1,.8,.4))+cells(X[2],473,(.1,.33,.5,.5),c="ink")+cells(X[3],473,(0,.33,.4,.2))
    o+=P(148,592,300,"similar_to","role")+chip(148,638,320,70,"language","german")+chip(148,734,320,70,"language","english")+cells(X[0],651,(1,0,.9,.1))+cells(X[0],747,(1,0,.1,.9))+line(702,673,756,712)+line(702,769,756,730)+cells(X[1],699,(1,0,.59,.41))+cells(X[2],699,(.1,.33,.44,.1),c="ink")+cells(X[3],699,(.1,0,.26,.04))
    for y in (327,495,721): o+=ctr(964,y-24,64,"×","font-size:34px;font-weight:700")+ctr(1230,y-24,64,"=","font-size:34px;font-weight:700")
    o+=line(1500,327,1548,556)+line(1500,503,1532,564)+line(1500,713,1532,612)+fill(1520,560,56,56,"+","ink",st="border-radius:28px;padding:0")+line(1580,588,1594,588,"none")+cells(X[4],566,(.72,.32,.6,.31),c="ink")
    return o+ctr(1565,626,227,"After a tanh","color:var(--grey)")+P(128,850,1300,"Darker means a higher number. The three shares of a number, from top to bottom, add up to 1.","","color:var(--grey)")
def d_gates():
    o=""
    for y,l,v,c in ((240,"Kind of token","language","ink"),(468,"Role","similar_to","f"),(696,"Kind of feature","language","f")):
        o+=f'<div class="card" style="left:128px;top:{y}px;width:400px;height:200px;align-items:center;text-align:center"><p class="sub">{l}</p><h3 style="color:var({C[c][0]})">{v}</h3></div>'+line(534,y+100,662,{240:500,468:568,696:636}[y])
    o+=node(672,438,300,260,"Learned weights","The same for<br>every link","ink")+line(978,568,1074,568)
    o+=f'<div class="card" style="left:1084px;top:240px;width:708px;height:656px"></div>'+ctr(1104,262,668,"One gate for each number","font-size:34px;font-weight:700")+cells(1124,322,(.1,.5,.8,.1),s=148,c="ink",gap=12,h=110,nums=True,fs=34)
    o+=ctr(1104,470,668,"Used for every pair of similar languages","color:var(--grey)")
    for i,(a,b) in enumerate((("dutch","german"),("dutch","english"),("new","german"))):
        y=530+i*118; o+=chip(1124,y,290,84,"language",a,"ink",24)+chip(1462,y,290,84,"language",b,"f",24)+line(1418,y+42,1458,y+42,"none","--f",5)
    return o
def d_levels():
    X=[128,740,1352]; Y=[288,482,676]; W=440; H=162; o="".join(ctr(x,236,W,t,"font-weight:700;font-size:34px") for x,t in zip(X,("Level 0","Level 1","Level 2")))
    N=[("language:dutch",("Itself","+ Germanic","+ Germanic<br>+ Indo-European")),("family:germanic",("Itself","+ Indo-European","+ Indo-European")),("family:indo_european",("Itself","Itself","Itself"))]
    path={(2,0),(1,1),(0,2)}
    for j in range(2):
        for r in range(3): o+=line(X[j]+W+6,Y[r]+H//2,X[j+1]-6,Y[r]+H//2,"end","--line",4)
        for r,role in ((0,"has_property"),(1,"part_of")): strong=(r+1,j) in path; o+=line(X[j]+W+6,Y[r+1]+40,X[j+1]-6,Y[r]+H-34,"end","--f",9 if strong else 4)
    for r,(n,know) in enumerate(N):
        for j in range(3): on=(r,j) in path; o+=node(X[j],Y[r],W,H,n,know[j],None,"border:5px solid var(--f);" if on else "")
    return o+P(128,858,1664,"Dutch has_property Germanic, and Germanic is part_of Indo-European. Every level reads the one before.","","color:var(--grey)")
def d_input():
    x0,s,w=440,136,128; o=""
    for y,t in ((258,"What is known"),(400,"Spans"),(648,"Characters"),(800,"Start and end")): o+=P(128,y,300,t,"","font-size:34px;font-weight:700")
    wx=x0+2*s; ww=2*s+w
    o+=chip(wx,240,ww,84,"concept","dog")+line(wx+ww//2,328,wx+ww//2,374,"none","--f",5)+P(wx+ww//2+14,332,160,"means","role")+chip(wx,378,ww,84,"segment","word","input")
    o+=chip(1300,240,492,84,"language","english")+line(1546,328,1546,480,"none","--f",5)+P(1330,384,204,"has_property","role","text-align:right")+chip(x0,484,9*s+w,84,"segment","text","input")
    o+=letters(x0,592,s,w,150)
    e=lambda i: x0+i*s-4
    o+=f'<div style="position:absolute;left:{e(0)}px;top:772px;width:{10*s}px;height:4px;background:var(--ink)"></div>'
    for i in range(11): b=i in (2,5); o+=f'<div style="position:absolute;left:{e(i)-(3 if b else 1)}px;top:{762}px;width:{6 if b else 3}px;height:24px;background:var({"--input" if b else "--ink"})"></div>'+ctr(e(i)-40,792,80,str(i),f"font-weight:{700 if b else 400};color:var({'--input' if b else '--grey'})")
    return o+P(x0,846,1352,"“dog” runs from 2 to 5, its letter “d” from 2 to 3, and the whole text from 0 to 10.")
def d_positions():
    x0,s=128,94; o=""
    for i in (2,5,6): o+=f'<div style="position:absolute;left:{x0+i*s-1}px;top:240px;width:3px;height:560px;background:var(--line)"></div>'
    for a,b,y,t in ((0,10,250,"a dog runs"),(0,1,430,"a"),(2,5,430,"dog"),(6,10,430,"runs"),(2,3,610,"d")): o+=fill(x0+a*s+3,y,(b-a)*s-6,130,t,"input",34,b-a!=1,"padding:0;")
    o+=f'<div style="position:absolute;left:{x0}px;top:800px;width:{10*s}px;height:4px;background:var(--ink)"></div>'+"".join(f'<div style="position:absolute;left:{x0+i*s-1}px;top:790px;width:3px;height:24px;background:var(--ink)"></div>'+ctr(x0+i*s-40,822,80,str(i),"color:var(--grey)") for i in range(11))
    for i,(t,u) in enumerate((("“d” lies inside “dog”","2 to 3 falls within 2 to 5"),("“runs” comes after “dog”","It starts at 6, after the end at 5"),("The text covers all of them","0 to 10 contains every other token"))): o+=card(1148,240+i*228,644,200,t,u)
    return o
def d_placeholder():
    y=286; o=fill(436,y,130,110,"a","input",34,False)+chip(590,y,560,110,"concept","animal","f",34)+fill(1174,y,310,110,"runs","input",34,False)+ctr(590,238,560,"means","","role")
    for i,n in enumerate(("dog","cat","horse")):
        x=128+i*568; o+=line(870+(i-1)*180,402,x+264,506,"end","--grey")+f'<p style="position:absolute;box-sizing:border-box;left:{x}px;top:516px;width:528px;height:120px;align-content:center;text-align:center;font-size:34px;font-weight:700;border-radius:16px;background:var(--input-t)">a <span style="color:var(--f)">{n}</span> runs</p>'
        o+=line(x+264,642,x+264,710,"none","--f",5)+P(x+282,656,160,"means","role")+chip(x,714,528,100,"concept",n)
    return o+ctr(128,844,1664,"Other tasks teach that a dog, a cat, and a horse are animals","font-size:34px;font-weight:700")
def d_question():
    x0,s,w=128,168,152; wx=x0+2*s; ww=2*s+w; cx=wx+ww//2
    o=card(1020,240,772,234,"The token says what is asked","Its place says about which part of the text")
    o+=chip(wx,240,ww,94,"class","noun","a")+line(cx,376,cx,338)+chip(wx,380,ww,94,"task","word_class","q")
    return o+letters(x0,488,s,w,130)+chip(x0,632,1664,94,"task","language","q")+line(960,730,960,786)+chip(716,790,488,100,"language","english","a")
def d_reading():
    x0,s,w=128,168,152; A=(.03,.01,.3,.26,.3,.01,.05,.02,.02,.02); import random; g=random.Random(7); o=letters(x0,240,s,w,90)
    order=sorted(range(10),key=lambda i:A[i])
    for i in order:
        cx=x0+i*s+w//2; o+=line(cx,494,round(960+(cx-960)*.2),686,"none","--q" if A[i]>.1 else "--line",max(3,round(A[i]*46)))
    for i in range(10):
        cx=x0+i*s+w//2
        for j in range(3): o+=f'<div style="position:absolute;left:{cx-30}px;top:{344+j*48}px;width:60px;height:42px;border-radius:10px;background:{shade(.15+.75*g.random(),"input")}"></div>'
    o+=chip(128,690,480,110,"task","word_class","q")+line(614,745,752,745)+node(760,690,400,110,"Attention","",None,"border:5px solid var(--q);")+line(1168,745,1300,745)+cells(1312,705,(.7,.2,.9,.4),s=80,c="q",gap=10,h=80)
    return o+ctr(1312,652,350,"Projection","font-size:34px;font-weight:700;color:var(--q)")+P(128,846,1664,"Example weights. A thicker line means more attention.","","color:var(--grey)")
def d_learning():
    o=""
    for x,t in ((128,"Before a training step"),(984,"After many steps")): o+=f'<div class="card" style="left:{x}px;top:240px;width:808px;height:656px;justify-content:flex-start;padding:24px 32px"><h3>{t}</h3></div>'
    def name(x,y,t,b=False,c="--ink"): return P(x,y,220,t,"",f"font-weight:{700 if b else 400};color:var({c})")
    o+=line(460,546,548,496,"end","--q",6)+line(688,416,600,466,"end","--a",6)+line(548,722,600,800,"end","--grey",6)
    o+=ball(430,562,28,"--q","diamond")+P(166,542,220,"Projection","","text-align:right;font-weight:700;color:var(--q)")+ball(710,404,18,"--a")+name(742,384,"Dutch",True)+ball(536,700,18,"--a")+name(568,680,"German")+ball(780,770,18,"--a")+name(700,796,"Japanese")
    o+=ring(1350,584,200)+line(1380,566,1448,528,"none","--a",8)+ball(1350,584,28,"--q","diamond")+P(1090,564,226,"Projection","","text-align:right;font-weight:700;color:var(--q)")+ball(1466,518,18,"--a")+name(1444,544,"Dutch",True)+ball(1512,800,18,"--a")+name(1544,780,"German")+ball(1688,640,18,"--a")+name(1612,664,"Japanese")
    return o+P(1130,322,560,"Wrong answers stay outside this line","","color:var(--a);font-weight:600")+P(160,836,500,"The right answer is not the nearest","","color:var(--grey)")
def d_newlabel():
    o=chip(128,240,500,100,"language","dutch","ink",34)
    for i,(r,k,v) in enumerate((("has_property","family","germanic"),("similar_to","language","german"),("similar_to","language","english"))): y=378+i*180; o+=P(128,y,300,r,"role")+chip(128,y+44,500,100,k,v)
    o+=line(640,568,694,568)+node(704,478,200,180,"Merge","",  "ink")+line(910,568,974,568)
    o+=f'<div class="card" style="left:984px;top:240px;width:808px;height:656px;justify-content:flex-end;padding:24px 32px"><p class="sub">Example positions</p></div>'
    for n,x,y in (("German",1450,370),("English",1220,610),("French",1130,730),("Spanish",1320,760),("Japanese",1590,680)): o+=ball(x,y,18,"--a")+P(x+30,y-20,200,n)
    return o+ball(1330,500,26,"--ink")+P(1392,478,400,"Dutch, no examples yet","","font-weight:700")+ring(1330,500,44,"--ink")
def d_strategies():
    o=""; word="maison"; k,g=68,10
    def c(x,y,ch,kind): 
        bg,co={"new":("var(--a)","--pale"),"old":("var(--a-t)","--ink"),"none":("var(--soft)","--ink"),"unsure":("var(--f-t)","--ink")}[kind]
        return f'<p style="position:absolute;left:{x}px;top:{y}px;width:{k}px;height:58px;align-content:center;text-align:center;font-size:34px;font-weight:700;border-radius:12px;background:{bg};color:var({co})">{ch}</p>'
    for i,(t,s,n,u) in enumerate((("One at a time","Each step sees what came before","6 steps","Reliable, slowest"),("All at once","No character sees another","1 step","Fastest, can mix two answers"),("In rounds","The least certain ones are redone","3 rounds here","In between"))):
        x=128+i*568; o+=f'<div class="card" style="left:{x}px;top:240px;width:528px;height:656px;justify-content:space-between;padding:24px 32px"><div><h3>{t}</h3><p class="sub">{s}</p></div><div><h3>{n}</h3><p class="sub">{u}</p></div></div>'; gx=x+35
        if i==0:
            for r in range(6):
                for j in range(6): o+=c(gx+j*(k+g),370+r*62,word[j] if j<=r else "&nbsp;","new" if j==r else "old" if j<r else "none")
        elif i==1:
            for j in range(6): o+=c(gx+j*(k+g),518,word[j],"new")
        else:
            for r,(wd,ks) in enumerate((("maysen",("new","new","unsure","new","unsure","new")),("maisen",("old","old","new","old","unsure","old")),("maison",("old","old","old","old","new","old")))):
                for j in range(6): o+=c(gx+j*(k+g),418+r*100,wd[j],ks[j])
    return o
def d_mixing():
    o=node(128,240,420,230,"Train","On a mix of tasks")+node(668,240,420,230,"Look again","The same held-out<br>examples for every task")+node(668,666,420,230,"Compare","Which answers changed<br>since the last look?")+node(128,666,420,230,"Adjust the mix","More of the tasks that<br>still change",None,"border:5px solid var(--ink);")
    o+=line(556,355,658,355)+line(878,478,878,656)+line(660,781,558,781)+line(338,658,338,480)
    o+=f'<div class="card" style="left:1168px;top:240px;width:624px;height:656px"></div>'+ctr(1188,262,584,"Hard tasks after<br>the same training","font-size:34px;font-weight:700;line-height:1.2")
    for x,v,l,c in ((1238,59,"Equal mix","--line"),(1502,85,"Adaptive mix","--ink")): h=v*4; o+=f'<div style="position:absolute;left:{x}px;top:{780-h}px;width:220px;height:{h}px;border-radius:10px 10px 0 0;background:var({c})"></div>'+ctr(x,780-h-42,220,f"{v}%","font-size:34px;font-weight:700;line-height:1.1")+ctr(x-20,790,260,l,"font-weight:600")
    return o+f'<div style="position:absolute;left:1208px;top:780px;width:544px;height:4px;background:var(--ink)"></div>'+ctr(1188,842,584,"Design check on made-up data","","small")

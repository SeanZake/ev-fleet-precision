"""Detailed EV dispatch workflow at the manuscript's 504-point span."""
import json
import os
from math import cos, hypot, pi, sin
from pathlib import Path

from reportlab.pdfbase.pdfmetrics import registerFont
from reportlab.pdfbase.ttfonts import TTFont

from .vector_primitives import Plate, FONTS, WHITE, blend, iso

HERE = Path(__file__).resolve().parent
INK = "#212C33"
BLUE = "#315C89"
AMBER = "#8C5C20"
VIOLET = "#67528B"
TEAL = "#20665B"
RUST, PEACH = "#984A36", "#FAEEE9"
GRAY = "#556975"
EDGE = "#C8D3D9"


def text(p, x, y, value, *, size=9.2, bold=False, align="left", ink=INK):
    p.txt(x, y, value, size, "bold" if bold else "sans", ink, align)


def mid(p, x, y, value, **style):
    text(p, x, y, value, align="center", **style)


def header(p, x, y, letter, title):
    text(p, x, y, f"{letter}.", size=11, bold=True)
    text(p, x+12, y, title, size=11, bold=True)


def panel(p, x, y, w, h, edge, fill, dash=False):
    p.pathdraw([("M",x,y),("L",x+w,y),("L",x+w,y+h),("L",x,y+h),("Z",)],
               fill, blend(WHITE,edge,.65), .7, (3,2) if dash else ())


def arrow(p, x, y, X, Y=None, ink=INK):
    p.arrow(x,y,X,y if Y is None else Y,ink,.83,3.6)


def diamond(p,x,y,r,fill,edge=None):
    p.poly([(x,y-r),(x+r,y),(x,y+r),(x-r,y)],fill,edge,.73)


def depot_panel(p, case):
    header(p, 8, 14, "a", "Shared depot and requests")
    loc = iso(p, 40.9, 42, .446)
    x,y=loc(108,6,18)
    p.line(x,y-1,88,29,GRAY,.6)
    text(p,99,25,"Charger",align="right")

    with p.group(0,0,"rc101-coordinates"):
        mid(p,147.5,26,"RC101 customers",bold=True)
        panel(p,103,32,40,53,GRAY,WHITE)
        panel(p,151,32,40,53,RUST,WHITE)
        coords=case["coordinates"]
        focus=str(case["focus"])
        def overview(cx,cy):
            return 110+cx*.53,82-cy*.53

        # The outlined footprint uses the exact view limits of the inset.
        left,right,bottom,top=14,26,74,86
        x0,y0=overview(left,top)
        x1,y1=overview(right,bottom)
        p.rect(x0,y0,x1-x0,y1-y0,PEACH)
        for customer,(cx,cy) in coords.items():
            x,y=overview(cx,cy)
            p.node(x,y,1.04,RUST if customer==focus else "#718A9B")
        dx,dy=overview(*case["depot"])
        diamond(p,dx,dy,2.55,INK)
        p.rect(x0,y0,x1-x0,y1-y0,None,RUST,.67)
        p.pathdraw([("M",x1,y0+1.6),("L",145,y0+1.6),("L",149,40)],
                   stroke=RUST,width=.63)

        # Share one scale within each map so neither map stretches the coordinates.
        zoom=3.04
        for customer,(cx,cy) in coords.items():
            if left <= cx <= right and bottom <= cy <= top:
                ix,iy=153+(cx-left)*zoom,42+(top-cy)*zoom
                if customer==focus:
                    p.node(ix,iy,3.25,WHITE,RUST,.93)
                    p.node(ix,iy,1.02,RUST)
                    text(p,ix+7,iy+3,focus,bold=True,ink=RUST)
                else:
                    p.node(ix,iy,1.8,"#718A9B")
        mid(p,123,98,f"{len(coords)} stops")
        mid(p,171,98,"Zoom",ink=RUST)

    diamond(p,12,86.8,2.5,INK)
    text(p,18,90,"Depot")
    p.node(49,86.8,1.6,"#718A9B")
    text(p,54,90,"Customer")
    mid(p,50,103,"Depot time (min)",ink=GRAY)
    plans=case["plans"]
    for origin,title,ids in ((8,"Requested",("V2-1","V1-1")),
                              (103,"Joint plan",("V2-2","V1-2"))):
        with p.group(0,0,"requested-bookings" if origin==8 else "joint-bookings"):
            p.rect(origin,109,87,48,WHITE,EDGE,.56)
            mid(p,origin+43.5,119,title,bold=True)
            def at(time):
                return origin+20+(time+90)*.56
            rows=[plans[key] for key in ids]
            if origin==8:
                lo=max(row["charge_from"] for row in rows)
                hi=min(row["charge_to"] for row in rows)
                p.rect(at(lo),123,at(hi)-at(lo),21,PEACH)
            for j,(key,row,y,ink) in enumerate(zip(ids,rows,(128,139),(BLUE,RUST))):
                text(p,origin+3,y+3,key[:2],ink=ink)
                p.rect(at(row["charge_from"]),y-2.8,
                       at(row["charge_to"])-at(row["charge_from"]),5.6,ink)
            for value in (-90,-45,15):
                mid(p,at(value),153,str(value).replace("-","−"),ink=GRAY)

    mid(p,51.5,167,"45 min overlap",size=8.15,ink=RUST)
    mid(p,146.5,167,"Adjacent bookings",size=8.15,ink=TEAL)


def cut_line(p,x,y,X,Y,start,stop,color,width=.75,dash=()):
    length=hypot(X-x,Y-y)
    dx,dy=(X-x)/length,(Y-y)/length
    p.line(x+start*dx,y+start*dy,X-stop*dx,Y-stop*dy,color,width,dash)


def graph(p,coords,edges,color,r=2.1):
    for a,b in edges:
        p.line(*coords[a],*coords[b],blend(WHITE,color,.75),.71)
    for i,(x,y) in enumerate(coords):
        p.node(x,y,r,color if i%3==0 else WHITE,color,.74)


def route(p,x,y,order,color,step=9.7,highlight=(),dashed=False):
    points=[x+i*step for i in range(len(order))]
    for a,b in zip(points,points[1:]):
        cut_line(p,a,y,b,y,3.05,3.05,color,.8,(1.5,1.3) if dashed else ())
    for xp,customer in zip(points,order):
        p.node(xp,y,2.65,WHITE if customer in highlight else color,
               RUST if customer in highlight else color,.85)
    return points


def matrix(p,x,y,data=None,cell=3.8,count=5,ink=VIOLET):
    if data is None:
        data=[[((row+1)*(col+2)+row)%7/7 if col>=row else 0
               for col in range(count)] for row in range(count)]
        scale=1
    else:
        scale=max(abs(float(v)) for row in data for v in row)
    for i,row in enumerate(data):
        for j,value in enumerate(row):
            v=float(value)
            hue=ink if v>0 else RUST
            fill=blend(WHITE,hue,.12+.77*abs(v)/scale) if v else WHITE
            if j<i:
                fill="#E9ECEF"
            p.rect(x+j*cell,y+i*cell,cell,cell,fill,blend(WHITE,ink,.35),.34)


def model_panel(p,case):
    header(p,202,14,"b","Route generation and encoding")
    with p.group(0,0,"gcn"):
        panel(p,202,25,69,91,BLUE,WHITE,True)
        mid(p,236.5,38,"GCN",bold=True,ink=BLUE)
        nodes=[(212,53),(221,47),(232,59),(213,68),(224,74),(232,78)]
        graph(p,nodes,[(0,1),(0,3),(0,2),(1,2),(2,3),(2,4),(2,5),(3,4),(4,5)],BLUE,1.82)
        arrow(p,236,64,241,ink=BLUE)
        for offset in (0,8):
            x=245+offset
            p.poly([(x,52),(x+6,49),(x+6,75),(x,78)],WHITE,BLUE,.63)
            for y in (57,64,71):
                p.node(x+2.8,y,1,BLUE)
        arrow(p,236.5,81,236.5,89,BLUE)
        for y,colour in ((96,BLUE),(104,TEAL)):
            route(p,220,y,(1,2,3,4),colour,10.7)
    arrow(p,273,69,280)
    with p.group(0,0,"route-booking-pools"):
        panel(p,282,25,105,91,AMBER,WHITE,True)

        text(p,289,39,"Local transfer",bold=True,ink=AMBER)
        a=case["plans"]["V2-1"]["route"]
        b=case["plans"]["V6-2"]["route"]
        focus=case["focus"]
        assert a[-1]==b[-1]==focus
        text(p,289,53,"V2",ink=BLUE)
        text(p,289,65,"V6",ink=TEAL)
        route(p,309,48,a[:-1],BLUE,11.2)
        route(p,320.2,64,b[:-1],TEAL,11.2)
        cx = 354
        for y, color in ((48, BLUE), (64, TEAL)):
            p.line(345.6, y, cx-5, y, color, .8)
            p.rect(cx-5, y-5.74, 10, 11.48, WHITE, RUST, .76, 1.25)
            mid(p,cx,y+3.0,str(focus),ink=RUST)
        p.arrow(cx,54.35,cx,57.85,RUST,.74,2.25)

        p.line(286,71.5,383,71.5,EDGE,.56)
        text(p,289,85,"Fleet-wide ALNS",bold=True,ink=AMBER)
        route(p,294,101,(1,3),BLUE,16.5,dashed=True)
        p.node(302,94,2.5,WHITE,RUST,.86)
        arrow(p,317,101,332,ink=AMBER)
        route(p,340,101,(1,2,3),TEAL,13,(2,))
    arrow(p,389,69,397)
    with p.group(0,0,"ising"):
        panel(p,399,25,97,91,VIOLET,WHITE,True)
        mid(p,447.5,38,"Route + booking",bold=True,ink=VIOLET)
        matrix(p,407,51,case["Q"],4.1,ink=VIOLET)
        arrow(p,446,70,454,ink=VIOLET)
        n=len(case["ids"])
        coords=[(472+15*cos(2*pi*i/n-pi/2),71+18*sin(2*pi*i/n-pi/2)) for i in range(n)]
        for i in range(n):
            for j in range(i+1,n):
                weight=abs(float(case["J"][i][j]))
                if weight:
                    p.line(*coords[i],*coords[j],blend(WHITE,VIOLET,.55),.43 if weight<7.2 else .73)
        group_colours={"V1":RUST,"V2":BLUE,"V4":GRAY,"V6":TEAL}
        for name,(x,y) in zip(case["ids"],coords):
            p.node(x,y,2.15,group_colours[name.split("-")[0]],WHITE,.5)
        mid(p,425.4,104,"QUBO")
        mid(p,471.5,104,"Ising")

    penalty_panel(p)


def penalty_panel(p):
    """Show the terms of V(x) alongside their scheduling meaning."""
    with p.group(0,0,"qubo-constraints"):
        panel(p,202,122,294,44,VIOLET,WHITE)

        for x in (257.5,315,371,427):
            p.line(x,126,x,162,EDGE,.53)
        mid(p,230,134,"QUBO penalty",size=8.3,bold=True,ink=VIOLET)
        mid(p,230,148,"PV(x)",size=10,bold=True,ink=VIOLET)
        mid(p,230,161,"P = R + 1",size=8)

        mid(p,286,133,"Vehicle",size=8.4,bold=True,ink=VIOLET)
        for x,bit in zip((270,281.5,293),(0,1,0)):
            p.rect(x,137,8.7,10.9,BLUE if bit else WHITE,BLUE,.65,1.2)
            mid(p,x+4.35,144.9,str(bit),size=7.1,ink=WHITE if bit else BLUE)
        mid(p,286,161,"(Σx − 1)²",size=8.5)

        mid(p,343,133,"Customer",size=8.4,bold=True,ink=VIOLET)
        p.line(324,138.2,345,143,TEAL,.8)
        p.line(324,147.7,345,143,GRAY,.65,(2,1.5))
        p.node(324,138.2,2.05,TEAL)
        p.node(324,147.7,2.05,WHITE,GRAY,.7)
        p.node(351,143,5.5,WHITE,TEAL,.8)
        mid(p,351,145.5,"4",size=7.35,ink=TEAL)
        mid(p,343,161,"(Σx − t)²",size=8.5)

        mid(p,399,133,"Shared charger",size=8.4,bold=True,ink=VIOLET)
        p.rect(393,136.6,12,13.4,PEACH)
        p.rect(379,138,25.5,3.55,BLUE)
        p.rect(393,144.6,23,3.55,RUST)
        for x in (393,405):
            p.line(x,136.4,x,150.3,RUST,.52,(1.45,1.1))
        mid(p,399,161,"xᵢ xⱼ",size=8.55)

        mid(p,461.5,133,"Blocked / outside",size=8.25,bold=True,ink=VIOLET)
        p.rect(439,137.4,27,4,GRAY)
        for x in range(441,465,4):
            p.line(x,141.1,x+2.7,137.7,"#B4C0C7",.43)
        p.rect(455.5,145,23.5,3.8,BLUE)
        p.rect(455.5,142.3,10.5,2.2,PEACH)
        p.line(483,144.7,487.1,148.8,RUST,.88)
        p.line(483,148.8,487.1,144.7,RUST,.88)
        mid(p,450.5,161,"zₒᵤₜ + Σ xᵢ",size=8.15)
        text(p,470,161,"(i in U)",size=6.1,ink=GRAY)


def state_bits(p,x,y,bits,colour,changed=None):
    for i,bit in enumerate(bits):
        accent=RUST if i==changed else colour
        p.rect(x+i*5.6,y,4.35,5.1,accent if bit else WHITE,accent,.55,.5)


def exact_lane(p):
    p.rect(127,199,257,27,WHITE,EDGE,.56)
    text(p,133,215.3,"Local",size=8.15,bold=True,ink=TEAL)
    root=(160,212.5)
    for level in range(3):
        for i in range(2**level):
            x=root[0]+10*level
            y=root[1]+((i+.5)/2**level-.5)*16
            if level:
                parent=root[1]+((i//2+.5)/2**(level-1)-.5)*16
                p.line(x-10,parent,x,y,TEAL,.55)
            p.node(x,y,1.25,WHITE,TEAL,.57)
    arrow(p,184,212.5,194,ink=TEAL)
    text(p,199,215.3,"Enumerate",size=8.1)
    p.line(246,203,246,222,"#B9D7D0",.59)
    text(p,253,215.3,"Fleet-wide",size=8.15,bold=True,ink=TEAL)
    # Two energy levels illustrate the conditional lower-bound certificate.
    p.line(303,220,326,220,TEAL,.9)
    p.line(303,207,326,207,TEAL,.74,(2,1.4))
    p.arrow(314.5,218.5,314.5,209,TEAL,.63,2.5)
    text(p,332,210,"Lower bound",size=7.75,ink=TEAL)
    text(p,332,222,"Feasible min.",size=7.75,ink=TEAL)
    p.arrow(385,213,399,213,TEAL,.82,3.5,(2.2,1.55))


def cpu_lane(p):
    y=242.5
    p.rect(127,230,257,25,WHITE,EDGE,.56)
    p.rect(133,y-6,15,12,WHITE,BLUE,.64,1.3)
    p.rect(136.5,y-3.2,8,6.4,"#DDEAF6",BLUE,.53,.7)
    for pin in (y-4,y,y+4):
        p.line(131,pin,133,pin,BLUE,.59)
        p.line(148,pin,150,pin,BLUE,.59)
    text(p,154,y+2.8,"CPU",size=8.4,bold=True,ink=BLUE)
    state_bits(p,181,y-2.55,(0,1,0,1),BLUE)
    arrow(p,205,y,218,ink=BLUE)
    state_bits(p,223,y-2.55,(0,1,1,1),BLUE,2)
    p.pathdraw([("M",251,y-4),("L",255,y-4),("L",255,y-1.4),
                ("L",259,y-1.4),("L",259,y+1.4),("L",263,y+1.4),
                ("L",263,y+4),("L",267,y+4)],stroke=BLUE,width=.7)
    text(p,270,y+2.5,"T↓",size=7.3,ink=BLUE)
    text(p,286,y+2.8,"min(1, exp(−ΔE/T))",size=8.15)
    arrow(p,354,y,365,ink=BLUE)
    state_bits(p,367,y-2.55,(0,1),BLUE)


def optical_train(p,x,y):
    """Illustrative opposite phases of oscillator pulses, with no device geometry."""
    p.line(x,y,x+41,y,blend(WHITE,VIOLET,.62),.55)
    for j,phase in enumerate((1,-1,1)):
        xx=x+4+j*13
        p.curve(xx-3,y,xx,y,xx,y-6*phase,xx+4,y-6*phase,VIOLET,.84)
        p.curve(xx+4,y-6*phase,xx+8,y-6*phase,xx+8,y,xx+10,y,VIOLET,.84)


def cim_lane(p):
    y=275.5
    p.rect(127,259,257,33,WHITE,EDGE,.56)
    text(p,132,y+2.75,"CIM",size=8.35,bold=True,ink=VIOLET)
    mid(p,178.5,y+2.75,"Qₛ = (Q + Qᵀ)/2",size=8.05)
    arrow(p,210,y,218,ink=VIOLET)
    optical_train(p,220,y)
    arrow(p,263,y,270,ink=VIOLET)
    mid(p,289,y+2.75,"x = (1+s)/2",size=7.7)
    state_bits(p,310,y-2.55,(0,1,1),VIOLET)
    arrow(p,330,y,348,ink=VIOLET)
    state_bits(p,351,y-2.55,(0,1,0),VIOLET,2)
    text(p,378,287.5,"Flip if ΔE < 0",size=7.3,align="right",ink=RUST)
    # A separate upper wire carries the original decoded candidate.
    p.pathdraw([("M",331,y),("L",331,262.5),("L",389,262.5)],
               stroke=VIOLET,width=.73)
    p.node(331,y,1.23,VIOLET)
    text(p,366,269.9,"Raw",size=6.9,ink=VIOLET)
    p.line(369,y,389,y,VIOLET,.74)


def coefficient_gate(p):
    mid(p,58.5,193,"Freeze and quantise",size=8.8,bold=True,ink=AMBER)
    p.rect(8,199,101,93,WHITE,EDGE,.56)
    for i in range(3):
        p.rect(14,209+i*4.8,3.9,3.9,blend(WHITE,VIOLET,.3+i*.18))
    for i,row in enumerate(((.72,.28,0),(0,.64,.39),(0,0,.79))):
        for j,tint in enumerate(row):
            p.rect(23+j*4.4,209+i*4.4,4.1,4.1,blend(WHITE,VIOLET,tint))
    mid(p,25,235,"h, J",size=8.9,ink=VIOLET)
    arrow(p,39,217,48,ink=AMBER)
    # Grid snapping for a common continuous input on two host grids.
    left, right=51,102
    p.line(left,208,right,208,"#C7B18E",.53)
    diamond(p,76,208,1.93,RUST)
    for y,step,snap,width in ((222,16,83,"8"),(243,6,75,"14")):
        p.line(left,y,right,y,AMBER,.71)
        for x in range(left,right+1,step):
            p.line(x,y-2.15,x,y+2.15,AMBER,.58)
        p.node(snap,y,2.07,WHITE,RUST,.76)
        mid(p,95,y-5,width+" bit",size=7.35,ink=AMBER)
    p.pathdraw([("M",76,210),("L",76,214),("L",83,214)],
               stroke=RUST,width=.66)
    p.arrow(83,214,83,219.5,RUST,.62,2.6)
    p.pathdraw([("M",73.5,211),("L",69,213),("L",69,234),("L",75,234)],
               stroke=RUST,width=.66)
    p.arrow(75,234,75,240.5,RUST,.62,2.6)
    mid(p,25,249,"Fixed A",size=7.3,ink=AMBER)
    p.line(14,254,103,254,"#D5C3A2",.55)
    mid(p,58.5,268,"θ → δ round(θ/δ)",size=8.5)
    mid(p,58.5,283,"J only / h and J",size=8.4,ink=AMBER)
    arrow(p,110,242.5,124,ink=VIOLET)
    p.line(118,213,118,275.5,VIOLET,.78)
    p.node(118,242.5,1.3,VIOLET)
    arrow(p,118,213,124,ink=VIOLET)
    arrow(p,118,275.5,124,ink=VIOLET)


def common_replay(p):
    mid(p,448.5,193,"Rescore and replay",size=8.85,bold=True,ink=TEAL)
    p.rect(401,199,95,93,WHITE,EDGE,.56)
    mid(p,448.5,215,"E = xᵀQx",size=10,bold=True,ink=TEAL)
    p.line(406,218.5,491,218.5,"#C7DED6",.54)

    # Two routes share a depot; dashed segments close the tours.
    depot=(413,232)
    routes=(
        (BLUE,(430,224),(451,224),(478,227),-1),
        (RUST,(432,239),(459,240),(483,235),1),
    )
    for colour,a,b,c,direction in routes:
        p.pathdraw([("M",*depot),("L",*a),("L",*b),("L",*c)],stroke=colour,width=.72)
        p.curve(*c,474,232+direction*1.5,434,232+direction*1.5,*depot,
                colour,.53,(1.4,1.15))
        for x,y in (a,b,c):
            p.node(x,y,1.78,WHITE,colour,.69)
    diamond(p,*depot,2.75,INK)

    # Replay reservations on a shared discrete time grid.
    x0,step=427,10.3
    for index in range(7):
        x=x0+index*step
        p.line(x,244,x,258.5,"#B6D0C7",.46)
    for row,(name,colour,start,duration) in enumerate(
            (("V2",BLUE,0,2),("V1",RUST,2,3))):
        y=245+row*7.2
        text(p,409,y+3.6,name,size=6.65,ink=colour)
        for slot in range(start,start+duration):
            p.rect(x0+slot*step+.3,y,step-.6,3.7,colour)
    p.arrow(x0,258.5,490,258.5,GRAY,.51,2.2)
    diamond(p,450,270,4.85,WHITE,TEAL)
    p.pathdraw([("M",448.1,270),("L",449.5,271.4),("L",452.4,268.5)],
               stroke=TEAL,width=.66)
    p.line(450,260.2,450,265.1,TEAL,.65)
    p.pathdraw([("M",445.15,270),("L",424,270),("L",424,279)],
               stroke=RUST,width=.67)
    p.node(424,282,3.1,WHITE,RUST,.61)
    p.line(422.7,280.7,425.3,283.3,RUST,.71)
    p.line(422.7,283.3,425.3,280.7,RUST,.71)
    p.pathdraw([("M",454.85,270),("L",475,270),("L",475,277)],
               stroke=TEAL,width=.68)
    mid(p,475,286.5,"C(x)",size=9.4,bold=True,ink=TEAL)


def process_flow(p):
    header(p,8,179,"c","From quantised coefficients to verified schedules")
    mid(p,255.5,193,"Exact checks and parallel solvers",size=8.9,bold=True)
    with p.group(0,0,"fixed-pool-and-grids"):
        coefficient_gate(p)
    with p.group(0,0,"reference-and-sampling"):
        exact_lane(p)
        cpu_lane(p)
        cim_lane(p)
        p.pathdraw([("M",380,242.5),("L",392,242.5),("L",392,275.5),("L",389,275.5),
                    ("M",389,262.5),("L",392,262.5)],stroke=VIOLET,width=.77)
        p.node(392,242.5,1.28,VIOLET)
        arrow(p,392,242.5,399,ink=VIOLET)
    with p.group(0,0,"common-scoring"):
        common_replay(p)


def main():
    data=json.loads((HERE/"case.json").read_text(encoding="utf-8-sig"))
    font_dir = Path(os.environ.get("TIMES_FONT_DIR", Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"))
    for slot,path in (("sans","times.ttf"),("bold","timesbd.ttf")):
        registerFont(TTFont(FONTS[slot][0],str(font_dir/path)))
        FONTS[slot]=(FONTS[slot][0],"Times New Roman, Times, serif")
    (HERE.parent/"figures").mkdir(exist_ok=True)
    p=Plate((HERE.parent/"figures"/"dispatch-mechanism"),504,300)
    with p.group(0,0,"a-depot"):
        depot_panel(p,data)
    with p.group(0,0,"b-model"):
        model_panel(p,data)
    with p.group(0,0,"c-unified-workflow"):
        process_flow(p)
    p.end()


if __name__=="__main__":
    main()



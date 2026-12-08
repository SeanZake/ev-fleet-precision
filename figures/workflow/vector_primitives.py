"""Vector drawing and depot geometry used by the workflow figure."""
from contextlib import contextmanager
import math
import xml.etree.ElementTree as ET

import pypdfium2 as pdfium
from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfgen.canvas import Canvas

NAVY="#18334B"
INK="#1E2D36"
MUTE="#4A6170"
LINE="#C0CFD5"
TEAL="#087B71"
BLUE="#276899"
ORANGE="#AF5127"
GOLD="#AB7928"
PLUM="#765784"
WHITE="#FFFFFF"
LIGHT="#EDF4F4"
SVG="http://www.w3.org/2000/svg"
ET.register_namespace("",SVG)
FONTS={"sans":("Atlas Sans","DejaVu Sans, Arial, sans-serif"),
       "bold":("Atlas Bold","DejaVu Sans, Arial, sans-serif"),
       "head":("Atlas Head","Georgia, Times New Roman, serif"),
       "zh":("Atlas Han","Microsoft YaHei, Noto Sans CJK SC, sans-serif"),
       "zhb":("Atlas Han Bold","Microsoft YaHei, Noto Sans CJK SC, sans-serif")}

class Plate:
    """One drawing, with matching PDF and editable SVG primitives in points."""
    def __init__(self,path,w,h):
        self.path,self.w,self.h=path,w,h
        path.parent.mkdir(parents=True,exist_ok=True)
        self.c=Canvas(str(path.with_suffix(".pdf")),pagesize=(w,h),invariant=True,pageCompression=0,initialFontName="Atlas Sans")
        self.c.setAuthor("")
        self.c.setTitle(path.stem.replace("-"," "))
        self.c.translate(0,h)
        self.c.scale(1,-1)
        self.root=self.g=ET.Element("{"+SVG+"}svg",width=f"{w}pt",height=f"{h}pt",viewBox=f"0 0 {w} {h}")
        self.rect(0,0,w,h,WHITE)

    def element(self,kind,attrs):
        return ET.SubElement(self.g,"{"+SVG+"}"+kind,{k:str(v) for k,v in attrs.items()})

    @contextmanager
    def group(self,x,y,name):
        old=self.g
        self.g=self.element("g",{"id":name,"transform":f"translate({x} {y})"})
        self.c.saveState()
        self.c.translate(x,y)
        try: yield
        finally: self.c.restoreState(); self.g=old

    def style(self,fill,stroke,width,dash=()):
        if fill: self.c.setFillColor(HexColor(fill))
        if stroke: self.c.setStrokeColor(HexColor(stroke))
        self.c.setLineWidth(width)
        self.c.setDash(dash)
        self.c.setLineJoin(1)
        self.c.setLineCap(1)
        return {"fill":fill or "none","stroke":stroke or "none","stroke-width":width,
                "stroke-linejoin":"round","stroke-linecap":"round",
                "stroke-dasharray":" ".join(map(str,dash)) if dash else "none"}

    def pathdraw(self,ops,fill=None,stroke=None,width=.75,dash=()):
        attrs=self.style(fill,stroke,width,dash)
        p=self.c.beginPath()
        methods={"M":p.moveTo,"L":p.lineTo,"C":p.curveTo,"Z":p.close}
        for cmd,*points in ops: methods[cmd](*points)
        self.c.drawPath(p,stroke=bool(stroke),fill=bool(fill))
        attrs["d"]=" ".join(cmd+" "+" ".join(f"{v:.3f}" for v in pts) for cmd,*pts in ops)
        self.element("path",attrs)

    def poly(self,pts,fill,stroke=None,width=.7):
        self.pathdraw([("M",*pts[0])]+[("L",*p) for p in pts[1:]]+[("Z",)],fill,stroke,width)

    def line(self,x,y,X,Y,color=LINE,width=.8,dash=()):
        self.pathdraw([("M",x,y),("L",X,Y)],stroke=color,width=width,dash=dash)

    def curve(self,x,y,a,b,d,e,X,Y,color=LINE,width=1,dash=()):
        self.pathdraw([("M",x,y),("C",a,b,d,e,X,Y)],stroke=color,width=width,dash=dash)

    def rect(self,x,y,w,h,fill,stroke=None,width=.7,r=0):
        attrs=self.style(fill,stroke,width)
        self.c.roundRect(x,y,w,h,r,fill=bool(fill),stroke=bool(stroke))
        self.element("rect",dict(attrs,x=x,y=y,width=w,height=h,rx=r))

    def oval(self,x,y,rx,ry,fill,stroke=None,width=.7):
        attrs=self.style(fill,stroke,width)
        self.c.ellipse(x-rx,y-ry,x+rx,y+ry,fill=bool(fill),stroke=bool(stroke))
        self.element("ellipse",dict(attrs,cx=x,cy=y,rx=rx,ry=ry))

    def node(self,x,y,r,fill,stroke=None,width=.8):
        self.oval(x,y,r,r,fill,stroke,width)

    def txt(self,x,y,s,size=9.1,font="sans",color=INK,align="left"):
        s=str(s)
        face,family=FONTS[font]
        glyphs=pdfmetrics.getFont(face).face.charToGlyph
        if any(ord(ch) not in glyphs for ch in s):
            raise ValueError(f"Missing glyph in {face}: {s}")
        self.c.saveState()
        self.c.translate(x,y)
        self.c.scale(1,-1)
        self.c.setFont(face,size)
        self.c.setFillColor(HexColor(color))
        {"left":self.c.drawString,"center":self.c.drawCentredString,"right":self.c.drawRightString}[align](0,0,s)
        self.c.restoreState()
        self.element("text",{"x":x,"y":y,"font-size":size,"font-family":family,
                     "font-weight":"bold" if font in ("bold","head","zhb") else "normal",
                     "text-anchor":{"left":"start","center":"middle","right":"end"}[align],"fill":color}).text=s

    def arrow(self,x,y,X,Y,color=NAVY,width=1.1,head=3.8,dash=()):
        self.line(x,y,X,Y,color,width,dash)
        a=math.atan2(Y-y,X-x)
        self.poly([(X,Y)]+[(X-head*math.cos(a+d),Y-head*math.sin(a+d)) for d in (-.52,.52)],color)

    def end(self):
        self.c.showPage()
        self.c.save()
        ET.ElementTree(self.root).write(self.path.with_suffix(".svg"),encoding="utf-8",xml_declaration=True)
        with pdfium.PdfDocument(str(self.path.with_suffix(".pdf"))) as doc:
            doc[0].render(scale=400/72).to_pil().save(self.path.with_suffix(".png"),dpi=(400,400))


def iso(p,x,y,scale=1):
    # Isometric coordinates share a ground plane. Depth increases towards the viewer.
    def at(u,v,z=0): return (x+scale*(u-v)*.90,y+scale*((u+v)*.32-z))
    def face(pts,fill,edge=None,lw=.5): p.poly([at(*a) for a in pts],fill,edge,lw)
    def slab(u,v,w,d,height,ground,top,left,right,edge="#526C76"):
        a,b,c,e=(u,v),(u+w,v),(u+w,v+d),(u,v+d)
        face([(*e,ground),(*c,ground),(*c,ground+height),(*e,ground+height)],left,edge)
        face([(*b,ground),(*c,ground),(*c,ground+height),(*b,ground+height)],right,edge)
        face([(*a,ground+height),(*b,ground+height),(*c,ground+height),(*e,ground+height)],top,edge)
    def seg(a,b,color,width=.65,dash=()): p.line(*at(*a),*at(*b),color,width,dash)
    # Yard, loading apron and two marked charging bays.
    slab(0,0,140,83,2,-2,"#E8EEEC","#CAD7D5","#BACCCB")
    for u in (70,93,116): seg((u,34,.4),(u,79,.4),WHITE,1.3)
    for v in (36,76): seg((70,v,.4),(116,v,.4),WHITE,1.3)
    slab(7,4,64,33,29,0,"#AFC6C8","#E6ECE7","#AABBB8")
    slab(5,2,68,37,2,29,"#E2EBE6","#9CADAA","#95A9AA")
    for u in range(14,71,9): seg((u,3,31.2),(u,38,31.2),"#BACDCA",.6)
    for u in (12,32,52):
        face([(u,37.15,0),(u+14,37.15,0),(u+14,37.15,18),(u,37.15,18)],"#546B75","#405762")
        for z in (4,8,12,16): seg((u+1,37.3,z),(u+13,37.3,z),"#B9CDD0",.5)
        slab(u-1,37,16,4,1,0,"#B8C5BE","#9EAFAA","#879895")
    # Dispatch boxes beside the warehouse.
    for u,v,z in [(14,48,0),(21,48,0),(17,55,0),(15,48,6)]:
        slab(u,v,6,6,6,z,"#E2C387","#C49F66","#A48251")
    def van(u,v,top,side,nose):
        slab(u,v,12,22,9,3,top,side,nose)
        slab(u,v+15,12,9,7,3,top,side,nose)
        face([(u+.8,v+24.1,6),(u+11.2,v+24.1,6),(u+11.2,v+24.1,9),(u+.8,v+24.1,9)],"#344F5E")
        for d in (4,18):
            wx,wy=at(u+12,v+d,2.7)
            p.oval(wx,wy,2.0*scale,2.3*scale,NAVY)
            p.node(wx,wy,.8*scale,"#D0D9DA")
        for a in (1.5,9.5): seg((u+a,v+24.15,4.1),(u+a+1.1,v+24.15,4.1),"#FFF3C1",1.1)
    van(75,44,"#A3C9E0","#5E9FC4","#4D88A5")
    van(99,46,"#F2BB82","#D8945D","#B57347")
    # Set the charger on a separate pad beyond the two projected vehicles.
    u,v=103,6
    slab(u-2,v-2,9,9,1,0,"#D5E3DF","#A5BDB7","#91ADA5")
    slab(u,v,5,5,17,1,"#E0F1E8","#58A89B","#379387")
    face([(u+.7,v+5.12,9),(u+4.2,v+5.12,9),(u+4.2,v+5.12,13),(u+.7,v+5.12,13)],NAVY)
    x1,y1=at(u+.2,v+5.1,6)
    x2,y2=at(87,44,5)
    p.curve(x1,y1,x1-4,y1+8,x2+11,y2-11,x2,y2,TEAL,1.15)
    p.node(x2,y2,1.1,TEAL)
    return at

def blend(a,b,t):
    def rgb(v):return tuple(int(v[i:i+2],16) for i in (1,3,5))
    return "#"+"".join(f"{round(v+(w-v)*t):02x}" for v,w in zip(rgb(a),rgb(b)))

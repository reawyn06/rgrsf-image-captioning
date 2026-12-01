"""Pillow-only grounding/attention audit; maps are diagnostics, not proof of grounding."""
import math
from PIL import Image,ImageDraw,ImageFont
from grsf_extract.core import LABELS

def clip_frame(image):
    w,h=image.size
    rw,rh=(224,int(224*h/w)) if w<=h else (int(224*w/h),224)
    frame=image.resize((rw,rh),Image.Resampling.BICUBIC)
    ox,oy=(rw-224)//2,(rh-224)//2
    return frame.crop((ox,oy,ox+224,oy+224))

def boxed(image,boxes,labels):
    out=image.copy();draw=ImageDraw.Draw(out);w,h=out.size
    for i,(box,label) in enumerate(zip(boxes,labels)):
        color=('#1fc8b0' if i%2 else '#ff9933');x1,y1,x2,y2=box
        if x2<=x1 or y2<=y1:continue
        draw.rectangle((x1*w,y1*h,x2*w,y2*h),outline=color,width=max(2,w//300))
        draw.text((x1*w+2,y1*h+2),f'{i}: {label}',fill=color,stroke_width=1,stroke_fill='black')
    return out

def heatmap(image,values,normalize=False):
    values=[float(v) for v in values]
    if normalize:
        high=max(values,default=0);values=[v/high if high>0 else 0 for v in values]
    if len(values)!=196:raise ValueError('Expected 14x14 patch map')
    overlay=Image.new('RGBA',(14,14));overlay.putdata([(255,80,0,int(180*min(1,max(0,v)))) for v in values])
    return Image.alpha_composite(image.convert('RGBA'),overlay.resize(image.size,Image.Resampling.NEAREST)).convert('RGB')

def panel_grid(panels,destination,columns=3):
    cellw,cellh=360,410;canvas=Image.new('RGB',(columns*cellw,math.ceil(len(panels)/columns)*cellh),'#eff4f8')
    draw=ImageDraw.Draw(canvas)
    for i,(title,img) in enumerate(panels):
        x=(i%columns)*cellw;y=(i//columns)*cellh
        img=img.copy();img.thumbnail((cellw-20,cellh-65))
        canvas.paste(img,(x+(cellw-img.width)//2,y+48))
        # Default font is deliberately ASCII-safe across Windows/Linux.
        draw.text((x+10,y+8),title[:100],fill='#123046')
    canvas.save(destination)

def graph_picture(g):
    m=len(g['entity_label_id']);size=max(700,min(1400,500+15*m));out=Image.new('RGB',(size,size),'white');d=ImageDraw.Draw(out)
    if not m:d.text((30,30),'Empty graph',fill='black');return out
    center=size/2;r=size*.37
    positions=[(center+r*math.cos(2*math.pi*i/m),center+r*math.sin(2*math.pi*i/m)) for i in range(m)]
    for j,(s,o) in enumerate(g['edge_index'].T.tolist()):
        x,y=positions[s];xx,yy=positions[o];d.line((x,y,xx,yy),fill='#b6c7d0',width=2)
        theta=math.atan2(yy-y,xx-x);end=(xx-18*math.cos(theta),yy-18*math.sin(theta))
        d.polygon([end,(end[0]-10*math.cos(theta-.5),end[1]-10*math.sin(theta-.5)),
                   (end[0]-10*math.cos(theta+.5),end[1]-10*math.sin(theta+.5))],fill='#337788')
        d.text(((x+xx)/2,(y+yy)/2),str(j),fill='#8c4900')
    for i,(x,y) in enumerate(positions):
        d.ellipse((x-14,y-14,x+14,y+14),fill='#125768');d.text((x-6,y-6),str(i),fill='white')
        d.text((x-25,y+18),LABELS['CLASSES'][int(g['entity_label_id'][i])],fill='black')
    return out

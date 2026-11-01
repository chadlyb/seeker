import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, pickle, copy, gc, sys, traceback
from matplotlib.backend_bases import MouseEvent, PickEvent
def mk():
    fig,ax=plt.subplots(); ax.plot([0,1],[0,1],label="s"); leg=ax.legend(); d=leg.set_draggable(True); fig.canvas.draw(); return fig,ax,leg,d
def counts(fig):
    return {k:len(v) for k,v in fig.canvas.callbacks.callbacks.items() if k in('pick_event','button_release_event','motion_notify_event')}
def drag(fig,leg,d,dx=30):
    bb=leg.get_window_extent(); x,y=(bb.x0+bb.x1)/2,(bb.y0+bb.y1)/2
    c=fig.canvas
    e=MouseEvent("button_press_event",c,x,y,1); c.callbacks.process("button_press_event",e)
    c.callbacks.process("pick_event",PickEvent("pick_event",c,e,leg,guiEvent=None))
    c.callbacks.process("motion_notify_event",MouseEvent("motion_notify_event",c,x+dx,y,1))
    c.callbacks.process("button_release_event",MouseEvent("button_release_event",c,x+dx,y,1))
    c.draw()
    return leg.get_window_extent().x0-bb.x0
def t(name,fn):
    try: print(name,'->',fn())
    except Exception as e: print(name,'-> EXC',type(e).__name__,e)
def t1():
    fig,ax,leg,d=mk(); s=pickle.dumps(fig); return len(s)>0
t('T1 issue pickle legend',t1)
def t2():
    fig,ax=plt.subplots(); a=ax.annotate("x",(.5,.5)); a.draggable(True); pickle.dumps(fig); return True
t('T2 pickle annotation',t2)
def t3():
    fig,ax,leg,d=mk(); s0=counts(fig); dx=drag(fig,leg,d); s1=counts(fig); dx2=drag(fig,leg,d); s2=counts(fig); return dict(init=s0,dx=dx,after=s1,dx2=dx2,after2=s2)
t('T3 drag twice in place',t3)
def t4():
    fig,ax,leg,d=mk(); f2=pickle.loads(pickle.dumps(fig)); f2.canvas.draw(); l2=f2.axes[0].get_legend(); d2=l2._draggable
    r=dict(after_load=counts(f2),dx=drag(f2,l2,d2),post=counts(f2))
    d2.disconnect(); r['disc']=counts(f2); r['dx_after_disc']=drag(f2,l2,d2); return r
t('T4 pickle roundtrip, drag, disconnect',t4)
def t5():
    fig,ax,leg,d=mk(); s0=counts(fig); leg.set_draggable(False); del d; gc.collect(); return dict(before=s0,after=counts(fig))
t('T5 set_draggable False, no ref held',t5)
def t6():
    fig,ax,leg,d=mk(); d.disconnect(); return counts(fig)
t('T6 d.disconnect() while ref held',t6)
def t7():
    fig,ax,leg,d=mk(); bb=leg.get_window_extent(); x,y=(bb.x0+bb.x1)/2,(bb.y0+bb.y1)/2; c=fig.canvas
    e=MouseEvent("button_press_event",c,x,y,1)
    c.callbacks.process("pick_event",PickEvent("pick_event",c,e,leg,guiEvent=None))
    d.disconnect()
    c.callbacks.process("motion_notify_event",MouseEvent("motion_notify_event",c,x+50,y,1)); c.draw()
    return dict(moved=leg.get_window_extent().x0-bb.x0,cb=counts(fig),got=d.got_artist)
t('T7 disconnect mid drag then motion',t7)
def t7b():
    fig,ax,leg,d=mk(); bb=leg.get_window_extent(); x,y=(bb.x0+bb.x1)/2,(bb.y0+bb.y1)/2; c=fig.canvas
    e=MouseEvent("button_press_event",c,x,y,1)
    c.callbacks.process("pick_event",PickEvent("pick_event",c,e,leg,guiEvent=None))
    leg.set_draggable(False)
    c.callbacks.process("motion_notify_event",MouseEvent("motion_notify_event",c,x+50,y,1)); c.draw()
    return dict(moved=leg.get_window_extent().x0-bb.x0,cb=counts(fig),got=d.got_artist)
t('T7b set_draggable(False) mid drag, ref held',t7b)
def t8():
    fig,ax,leg,d=mk(); bb=leg.get_window_extent(); x,y=(bb.x0+bb.x1)/2,(bb.y0+bb.y1)/2; c=fig.canvas
    leg.remove()
    r=[]
    for ev in ("motion_notify_event","button_release_event","motion_notify_event"):
        c.callbacks.process(ev,MouseEvent(ev,c,x,y,1)); r.append(counts(fig))
    return r
t('T8 remove legend then events',t8)
def t9():
    fig,ax=plt.subplots(); a=ax.annotate("x",(.5,.5)); d=a.draggable(True); fig.canvas.draw(); c=fig.canvas
    a.remove()
    r=[]
    for ev in ("motion_notify_event","button_release_event"):
        c.callbacks.process(ev,MouseEvent(ev,c,1,1,1)); r.append(counts(fig))
    return r
t('T9 remove annotation then events',t9)
def t10():
    fig,ax,leg,d=mk(); f2=copy.deepcopy(fig); f2.canvas.draw(); l2=f2.axes[0].get_legend(); return dict(dx=drag(f2,l2,l2._draggable),orig=counts(fig),copy=counts(f2))
t('T10 deepcopy',t10)
def t11():
    fig,ax,leg,d=mk(); from matplotlib.backends.backend_agg import FigureCanvasAgg; c2=FigureCanvasAgg(fig); fig.canvas.draw(); return dict(canvas_same=d.canvas is fig.canvas,dx=drag(fig,leg,d),cids=hasattr(d,'cids'))
t('T11 swap canvas, drag',t11)
def t12():
    fig=plt.figure(); f=fig.subfigures(1,1); ax2=f.subplots(); ax2.plot([0,1],label='a'); l=ax2.legend(); dd=l.set_draggable(True); fig.canvas.draw(); s=pickle.dumps(fig); return dict(ok=True,dx=drag(fig,l,dd))
t('T12 subfigure',t12)
def t13():
    fig,ax,leg,d=mk(); leg.set_draggable(False); leg.set_draggable(True); gc.collect(); return (counts(fig), pickle.dumps(fig) is not None)
t('T13 toggle',t13)
def t14():
    fig,ax,leg,d=mk(); bb=leg.get_window_extent(); x,y=(bb.x0+bb.x1)/2,(bb.y0+bb.y1)/2; c=fig.canvas
    # pickle during a drag
    e=MouseEvent("button_press_event",c,x,y,1)
    c.callbacks.process("pick_event",PickEvent("pick_event",c,e,leg,guiEvent=None))
    s=pickle.dumps(fig); c.callbacks.process("button_release_event",MouseEvent("button_release_event",c,x,y,1))
    return len(s)>0
t('T14 pickle mid drag',t14)
def t15():
    n=[0]; fig,ax,leg,d=mk(); orig=d._check_still_parented
    def wrap():
        n[0]+=1; return orig()
    d._check_still_parented=wrap
    c=fig.canvas
    c.callbacks.callbacks['motion_notify_event']
    return dict(motion_cb_connected_before_any_pick=len(c.callbacks.callbacks.get('motion_notify_event',{})))
t('T15 idle motion connected',t15)

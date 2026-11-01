import matplotlib; matplotlib.use('agg')
import matplotlib.pyplot as plt, pickle, copy, traceback, pickletools
from matplotlib.backend_bases import MouseEvent, PickEvent, FigureCanvasBase
def T(name,f):
    try: print(name,'->',f())
    except Exception as e: print(name,'EXC',type(e).__name__,e)
def mk():
    fig,ax=plt.subplots(); ax.plot([0,1],[0,1],label='a'); leg=ax.legend(); leg.set_draggable(True); return fig,ax,leg
def t_pickle():
    fig,ax,leg=mk(); p=pickle.dumps(fig); return 'FigureCanvasAgg' in [a for o,a,_ in pickletools.genops(p)]
T('pickle-legend canvas in stream',t_pickle)
def t_ann():
    fig,ax=plt.subplots(); a=ax.annotate('x',(0,0)); d=a.draggable(True); p=pickle.dumps(fig); f2=pickle.loads(p); return type(d).__name__
T('pickle-annotation',t_ann)
def drag(fig,leg,draggable):
    fig.canvas.draw()
    bb=leg.get_window_extent(); x,y=bb.x0+3,bb.y0+3
    before=draggable.get_loc_in_canvas() if hasattr(draggable,'get_loc_in_canvas') else None
    MouseEvent('button_press_event',fig.canvas,x,y,1)._process()
    assert draggable.got_artist, 'no pick'
    n_motion=len(fig._canvas_callbacks.callbacks.get('motion_notify_event',{}))
    MouseEvent('motion_notify_event',fig.canvas,x+40,y+40,1)._process()
    MouseEvent('button_release_event',fig.canvas,x+40,y+40,1)._process()
    n2=len(fig._canvas_callbacks.callbacks.get('motion_notify_event',{}))
    return before, draggable.get_loc_in_canvas(), 'motion cbs during/after',n_motion,n2
def t_drag():
    fig,ax,leg=mk(); return drag(fig,leg,leg._draggable)
T('drag live',t_drag)
def t_drag_unpickled():
    fig,ax,leg=mk(); f2=pickle.loads(pickle.dumps(fig)); l2=f2.axes[0].get_legend()
    return drag(f2,l2,l2._draggable)
T('drag after unpickle',t_drag_unpickled)
def t_unp_disconnect():
    fig,ax,leg=mk(); f2=pickle.loads(pickle.dumps(fig)); l2=f2.axes[0].get_legend()
    before={k:len(v) for k,v in f2._canvas_callbacks.callbacks.items()}
    l2.set_draggable(False)
    after={k:len(v) for k,v in f2._canvas_callbacks.callbacks.items()}
    return before,after, hasattr(l2._draggable,'x')
T('disconnect after unpickle',t_unp_disconnect)
def t_identity():
    fig,ax,leg=mk(); f2=pickle.loads(pickle.dumps(fig)); l2=f2.axes[0].get_legend()
    ds=getattr(l2._draggable,'_disconnectors',None)
    return ds and ds[0].func.__self__ is f2._canvas_callbacks
T('registry identity',t_identity)
def t_removed():
    fig,ax,leg=mk(); d=leg._draggable; fig.canvas.draw()
    bb=leg.get_window_extent(); x,y=bb.x0+3,bb.y0+3
    MouseEvent('button_press_event',fig.canvas,x,y,1)._process()
    leg.remove()
    MouseEvent('motion_notify_event',fig.canvas,x+5,y+5,1)._process()
    MouseEvent('button_release_event',fig.canvas,x+5,y+5,1)._process()
    return 'ok', {k:len(v) for k,v in fig._canvas_callbacks.callbacks.items() if k in('pick_event','button_release_event','motion_notify_event')}
T('remove artist mid-drag',t_removed)
def t_removed2():
    fig,ax,leg=mk(); d=leg._draggable; fig.canvas.draw()
    leg.remove()
    d.disconnect(); return 'disconnect ok'
T('disconnect after remove',t_removed2)
def t_cids():
    fig,ax=plt.subplots(); a=ax.annotate('x',(0,0)); d=a.draggable(True); return d.cids
T('public cids attr',t_cids)
def t_canvas_swap():
    fig,ax,leg=mk(); d=leg._draggable; old=fig.canvas
    c2=FigureCanvasBase(fig); import matplotlib.backends.backend_agg as b; c3=b.FigureCanvasAgg(fig)
    return d.canvas is fig.canvas, drag(fig,leg,d)
T('canvas swap then drag',t_canvas_swap)
def t_deepcopy():
    fig,ax,leg=mk(); f2=copy.deepcopy(fig); return f2 is not fig
T('deepcopy',t_deepcopy)
def t_subfig():
    fig=plt.figure(); sf=fig.subfigures(1,2)[0]; ax=sf.subplots(); ax.plot([1],label='x'); l=ax.legend(draggable=True); return pickle.loads(pickle.dumps(fig)) is not None, l._draggable.canvas is fig.canvas
T('subfigure',t_subfig)
def t_figlegend():
    fig,ax=plt.subplots(); ax.plot([1],label='x'); l=fig.legend(draggable=True); pickle.loads(pickle.dumps(fig)); return 'ok'
T('figlegend',t_figlegend)

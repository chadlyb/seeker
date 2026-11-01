import matplotlib; matplotlib.use('agg')
import matplotlib.pyplot as plt, pickle
from matplotlib.backend_bases import MouseEvent
import matplotlib.backends.backend_agg as b
def mk():
    fig,ax=plt.subplots(); ax.plot([0,1],[0,1],label='a'); leg=ax.legend(); leg.set_draggable(True); return fig,ax,leg
def cnt(fig): return {k:len(v) for k,v in fig._canvas_callbacks.callbacks.items() if k in('pick_event','button_release_event','motion_notify_event')}
def drag(fig,leg,d):
    fig.canvas.draw()
    bb=leg.get_window_extent(); x,y=bb.x0+3,bb.y0+3
    before=(leg._loc if not isinstance(leg._loc,int) else leg._loc)
    MouseEvent('button_press_event',fig.canvas,x,y,1)._process()
    got=d.got_artist; c0=cnt(fig)
    MouseEvent('motion_notify_event',fig.canvas,x+40,y+40,1)._process()
    MouseEvent('button_release_event',fig.canvas,x+40,y+40,1)._process()
    return 'picked',got,'loc',before,'->',leg._loc,'cbs during',c0,'after',cnt(fig)
for name,f in {
 'live':lambda:(lambda t:drag(t[0],t[2],t[2]._draggable))(mk()),
 'unpickled':lambda:(lambda g:drag(g,g.axes[0].get_legend(),g.axes[0].get_legend()._draggable))(pickle.loads(pickle.dumps(mk()[0]))),
}.items():
    try: print(name,drag and f())
    except Exception as e: import traceback; traceback.print_exc()
fig,ax,leg=mk(); d=leg._draggable; b.FigureCanvasAgg(fig); print('canvas-swap',d.canvas is fig.canvas, drag(fig,leg,d))
fig,ax=plt.subplots(); a=ax.annotate('x',(.5,.5),xycoords='axes fraction'); d=a.draggable(True); fig.canvas.draw()
bb=a.get_window_extent(); x,y=bb.x0+1,bb.y0+1; p0=a.xyann
MouseEvent('button_press_event',fig.canvas,x,y,1)._process(); MouseEvent('motion_notify_event',fig.canvas,x+40,y+40,1)._process(); MouseEvent('button_release_event',fig.canvas,x+40,y+40,1)._process(); print('annotation drag',d.got_artist,p0,a.xyann)
try:
    import PyQt5; print('pyqt5')
except Exception as e: print('no pyqt5')

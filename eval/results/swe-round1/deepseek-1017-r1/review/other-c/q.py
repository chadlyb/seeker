from PyQt5.QtWidgets import QApplication
app=QApplication([])
import matplotlib
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
import pickle
fig=Figure(); c=FigureCanvasQTAgg(fig); ax=fig.add_subplot(111); ax.plot([0,1],[1,2],label='s'); leg=ax.legend(); leg.set_draggable(True)
a=ax.annotate('x',(0,0)); a.draggable(True)
print(type(fig.canvas).__name__)
try:
    d=pickle.dumps(fig); print('dumps ok',len(d)); print(type(pickle.loads(d).canvas).__name__)
except Exception as e: print('EXC',type(e).__name__,e)

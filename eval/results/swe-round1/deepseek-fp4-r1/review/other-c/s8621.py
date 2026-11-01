import warnings
warnings.simplefilter('ignore')
from docutils import nodes
from sphinx.builders.html.transforms import KeyboardTransform
from docutils.utils import new_document
from docutils.frontend import OptionParser
from docutils.parsers.rst import Parser

def render(text):
    doc=new_document('x',OptionParser(components=(Parser,)).get_default_values())
    p=nodes.paragraph(); lit=nodes.literal('',text,classes=['kbd']); p+=lit; doc+=p
    t=KeyboardTransform.__new__(KeyboardTransform); t.document=doc
    t.run()
    if len(lit.children)==1 and isinstance(lit[0],nodes.Text): return '[%s]'%lit.astext()
    out=[]
    for c in lit.children:
        out.append('[%s]'%c.astext() if isinstance(c,nodes.literal) else repr(c.astext()))
    return ' '.join(out)

for s in ['-','+','^','Shift-+','Alt+^','Ctrl+-','Ctrl--','Ctrl-^','Control+X','Control+Alt+Delete','M-x  M-s','M-x M-s','--','++','+-','---','x-','-x','x+','a-b','Shift-+-x','Ctrl-+ x','Ctrl- x','Ctrl+ x','C-x -','x--y','a-+b','a+^b','- -','- x','x -','+ +','Ctrl + +','Ctrl + -','Ctrl + Shift','a - b','Page Up','Ctrl+Page Up',' x','x ','a\tb','a\nb','Shift-+ -']:
    try: print(repr(s).ljust(24),render(s))
    except Exception as e: print(repr(s).ljust(24),'EXC',type(e).__name__,e)

import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
x,y,w = make_data()
cell('mi/plain/base', nmi.mi, x=x, y=y)
cell('mi/plain/win', nmi.mi, x=x, y=y, window_size=5)

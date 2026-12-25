from PySide6.QtWidgets import QDialog
from reproduce import *
from trace_studio.ui.app import MainWindow,QApplication,STYLE,Qt,QTimer,__version__
import tempfile,dataclasses
app=QApplication([])
app.setStyle('Fusion')
app.setStyleSheet(STYLE)
tmp=tempfile.TemporaryDirectory()
w=MainWindow(tmp.name)
w.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating,True)
w.resize(1600,900)
w.move(-3000,0)
w.settings.hide()
w.show()
out=HERE.parent/'screenshots'
out.mkdir(exist_ok=True)
def wait():
 for j in range(6000):
    app.processEvents()
    if j>12 and not w.busy:return
    time.sleep(.005)
 raise TimeoutError()
wait()
w.store.add([dataclasses.replace(r,uuid=f'R{i:02}') for i,r in enumerate(records(),1)])
for p in sorted(RAW.glob('base*.json.gz')):
 i=p.name[4:6]
 r=json.loads((RAW/f'base{i}.result').read_bytes())
 w.store.save(dict(r,uuid='R'+i,versions={'trace':__version__}),json.load(gzip.open(p)))
w.restore_library()
wait()
def select(i):
 w.library.setCurrentItem(w.items[f'R{i:02}'])
 wait()
 assert w.sim is not None
 print(w.sim.name,len(w.frames),flush=True)
def shot(name,t,tab=0,widget=None):
 w.tabs.setCurrentIndex(tab)
 w.seek(round(t*120))
 wait()
 assert (widget or w).grab().save(str(out/(name+'.png')))
 if tab==1:print(w.debug.flow_title.text(),flush=True)
select(1)
shot('01_floatshot',4)
shot('02_library',4,0,w.library)
select(14)
shot('03_micro',2)
select(20)
shot('04_angle',4)
shot('11_search',.6)
shot('09_flow',4,1)
shot('10_tracks',4,1,w.debug)
w.settings.show()
shot('12_settings',4)
w.settings.hide()
shot('13_result',4,2)
for i,n in [(0,'14_speed'),(2,'15_error')]:
 w.analysis.choice.setCurrentIndex(i)
 shot(n,4,2,w.analysis)
def heat():
 d=app.activeModalWidget()
 if d:
    d.grab().save(str(out/'16_heat.png'))
    assert isinstance(d, QDialog)
    d.accept()
QTimer.singleShot(500,heat)
w.analysis.heat()
select(6)
shot('05_fourshot',5.5)
shot('06_vision',5.5,1)
for j,widget in enumerate(w.debug.images):
 widget.grab().save(str(out/(f'07_stage{j+1}.png')))
shot('08_mask',5.5,1,w.debug)
select(12)
shot('17_work',5,2)
select(7)
shot('18_windows',7,2)
w.close()
app.processEvents()

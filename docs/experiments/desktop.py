"""Reproduce the two 60-second Qt runs. Uses an isolated SQLite directory."""
from reproduce import *
from trace_studio.ui.app import MainWindow,QApplication,STYLE,Qt
from trace_studio.ui.analytics import series
import tempfile,hashlib
def main():
    app=QApplication([])
    app.setStyle("Fusion")
    app.setStyleSheet(STYLE)
    cv2.setNumThreads(3)
    with tempfile.TemporaryDirectory() as temp:
        w=MainWindow(temp)
        def wait():
            while w.busy:
                app.processEvents()
                time.sleep(.003)
        w.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating,True)
        w.resize(1366,720)
        w.move(-1300,0)
        w.settings.hide()
        w.show()
        wait()
        w.store.add([records()[19]])
        w.restore_library()
        wait()
        w.grab()
        for _ in range(120):
            w.draw();app.processEvents();time.sleep(.016)
        results=[]
        for mode in ('live','saved'):
            w.jump(0)
            if mode=='live':w.calculate(True)
            else:w.resume()
            start=time.perf_counter()
            stamps=[]
            while w.playing and time.perf_counter()-start<180:
                app.processEvents()
                if w.swaps and (not stamps or w.swaps[-1]!=stamps[-1]):stamps.append(w.swaps[-1])
                time.sleep(.001)
            wall=time.perf_counter()-start
            wait()
            assert w.result and w.tick>=7200 and len(stamps)>0
            elapsed=np.diff(stamps)*1000
            result=dict(mode=mode,renderer=w.views[0].ctx.info['GL_RENDERER'],duration_s=wall,frames=len(stamps),
                        fps=len(stamps)/wall,p50_ms=float(np.median(elapsed)),p95_ms=float(np.percentile(elapsed,95)),
                        cv_ms=w.result['stats'],window=[w.width(),w.height()])
            print(result,flush=True)
            np.savetxt(RAW/(mode+'.csv'),np.array(stamps)-start,header="seconds",comments='')
            results.append(result)
            save(HERE/'desktop.json',results)
        for rate in range(4):
            w.speed.setCurrentIndex(rate)
            w.jump(360)
            w.resume()
            t=time.perf_counter()
            while time.perf_counter()-t<1:
                app.processEvents();time.sleep(.002)
            w.pause()
            print(rate,w.tick,flush=True)
        w.close()
        app.processEvents()
if __name__=="__main__":main()


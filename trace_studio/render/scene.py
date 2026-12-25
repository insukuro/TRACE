"""Two independent Qt viewports. GPU resources belong to the widget context."""
import os
from typing import TYPE_CHECKING
from PySide6.QtCore import Qt, QRectF, QPointF, Signal
from PySide6.QtGui import QImage, QPainter, QColor, QPen
from PySide6.QtWidgets import QWidget
from PySide6.QtOpenGLWidgets import QOpenGLWidget
import moderngl
from .raster import W, H, project, axes, render, focal, background, bytes_to_rgb, grid_phase
from ..vision.detector import detect
import cv2 as cv


def qimage(rgb):
    return QImage(rgb.data, rgb.shape[1], rgb.shape[0], rgb.strides[0], QImage.Format.Format_RGB888).copy()


def debug_frames(balls, snap, c, tick):
    rgb = render(balls, snap["aim"], c)
    image, mask, _ = detect(rgb, c, tick)
    boxes = image.copy()
    flow = image.copy()
    tracks = rgb.copy()
    for tr in snap["tracks"]:
        x, y, w, h = tr["box"]
        point = tuple(round(v) for v in tr["centroid"])
        cv.rectangle(boxes, (x, y), (x+w, y+h), (83, 211, 255))
        if tr["flow"]:
            start = tuple(round(x-8*y) for x, y in zip(point, tr["flow"]))
            cv.circle(flow, point, 6, (70, 216, 245), 1, cv.LINE_AA)
            if start == point:
                cv.circle(flow, point, 2, (255, 213, 94), -1)
            else:
                cv.arrowedLine(flow, start, point, (255, 213, 94), 2, cv.LINE_AA, tipLength=.28)
        cv.putText(tracks, str(tr["id"]), point, cv.FONT_HERSHEY_SIMPLEX, .5, (100, 255, 164))
        p = project(axes(*tr["future"])[2], axes(*snap["aim"]), focal(c["fov"]))
        if p and c["predict"]:
            cv.circle(tracks, tuple(round(x) for x in p), max(3, w//2), (255, 216, 70))
    return [rgb, image, cv.cvtColor(mask, cv.COLOR_GRAY2RGB), boxes, flow if c["flow"] else None, tracks]


CPU = os.getenv("TRACE_CPU") == "1" or os.getenv("QT_QPA_PLATFORM") in ("offscreen", "minimal")
if TYPE_CHECKING:
    Base = QOpenGLWidget
else:
    Base = QWidget if CPU else QOpenGLWidget

VERT = """#version 330
out vec2 uv;
void main(){
 vec2 q=vec2((gl_VertexID<<1)&2,gl_VertexID&2);
 uv=vec2(q.x,1.-q.y);
 gl_Position=vec4(q*2.-1.,0.,1.);
}"""
FRAG = """#version 330
uniform sampler2D bg;
uniform sampler2D overlay;
uniform vec4 balls[128];
uniform int count;
uniform float f;
uniform vec3 tint;
uniform vec2 phase;
in vec2 uv;
out vec4 frag;
void main(){
 vec3 ray=normalize(vec3((uv-0.5)*vec2(640.,-360.),f));
 vec3 col=texture(bg,uv).rgb;
 if(phase.x>=0.){
   vec2 cell=mod(uv*vec2(640.,360.)+phase,32.);
   col=mix(vec3(34.,48.,66.),vec3(21.,31.,45.),smoothstep(0.1,1.,min(abs(cell.x-.5),abs(cell.y-.5))))/255.;
 }
 float best=1e10;
 for(int i=0;i<count;i++){
  vec3 v=balls[i].xyz;
  float r=balls[i].w;
  float z=dot(ray,v);
  float d=z*z-dot(v,v)+r*r;
  if(v.z>r && d>=0. && z-sqrt(d)<best){
    best=z-sqrt(d);
    col=tint*(0.7+0.3*sqrt(d)/r);
  }
 }
 vec4 layer=texture(overlay,uv);
 frag=vec4(mix(col,layer.rgb,layer.a),1.);
}"""


class Viewport(Base):
    expand = Signal()

    def __init__(self, color):
        super().__init__()
        if not CPU:
            fmt = self.format()
            fmt.setSwapInterval(0)
            self.setFormat(fmt)
        self.color = color
        self.setMinimumSize(150, 100)
        self.data = None
        self.gpu = False

    def initializeGL(self):
        try:
            self.ctx = moderngl.create_context(require=330)
            self.program = self.ctx.program(vertex_shader=VERT, fragment_shader=FRAG)
            self.vao = self.ctx.vertex_array(self.program, [])
            self.tex = self.ctx.texture((W, H), 3)
            self.overlay = self.ctx.texture((W, H), 4)
            self.program['overlay'] = 1
            self.mode = None
            self.gpu = True
            self.context().aboutToBeDestroyed.connect(self.release)
        except Exception as exc:  # pylint: disable=broad-exception-caught
            self.setToolTip(f"CPU · {exc}")

    def release(self):
        if self.gpu:
            self.makeCurrent()
            for item in (self.overlay, self.tex, self.vao, self.program):
                item.release()
            self.doneCurrent()
            self.gpu = False

    def mouseDoubleClickEvent(self, event):
        self.expand.emit()

    def set_data(self, *args):
        self.data = args or None
        self.update()

    def paintGL(self):
        self.draw()

    if CPU:
        def paintEvent(self, event):
            self.draw()

    def draw(self):
        scale = min(self.width()/W, self.height()/H)
        x, y = (self.width()-W*scale)/2, (self.height()-H*scale)/2
        if not self.data:
            p = QPainter(self)
            p.fillRect(self.rect(), QColor("#0B0F16"))
            p.setPen(QColor("#8194ab"))
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "Нет кадра")
            p.end()
            return
        balls, aim, c, snap, trail, layers, marker = self.data
        layer = None
        basis = axes(*aim)
        f = focal(c["fov"])
        if self.gpu and len(balls) <= 128:
            from .simulation import dot
            pr = self.program
            ctx = self.ctx
            fb = ctx.detect_framebuffer(self.defaultFramebufferObject())
            fb.use()
            ctx.disable(moderngl.DEPTH_TEST | moderngl.BLEND | moderngl.CULL_FACE)
            ctx.clear(.043, .059, .086)
            d = self.devicePixelRatioF()
            ctx.viewport = (round(x*d), round(y*d), round(W*scale*d), round(H*scale*d))
            if self.mode != c["background"]:
                self.mode = c["background"]
                self.tex.write(background(self.mode).tobytes())
            self.tex.use()
            pr["phase"] = grid_phase(aim, f) if self.mode == "Сетка" else (-1., -1.)
            pr["count"] = len(balls)
            pr["tint"] = tuple(a/255 for a in bytes_to_rgb(c["color"]))
            pr["f"] = f
            pr["balls"] = [(*(dot(v, a) for a in basis), r)
                           for _, v, r in balls]+[(0., 0., 0., 0.)]*(128-len(balls))
            layer = QImage(W, H, QImage.Format.Format_RGBA8888)
            layer.fill(Qt.GlobalColor.transparent)
            p = QPainter(layer)
        else:
            p = QPainter(self)
            p.fillRect(self.rect(), QColor("#0B0F16"))
            p.drawImage(QRectF(x, y, W*scale, H*scale), qimage(render(balls, aim, c)))
            p.translate(x, y)
            p.scale(scale, scale)
        p.setClipRect(0, 0, W, H)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        center = QPointF(W/2, H/2)

        def point(a):
            pos = project(axes(*a)[2], basis, f)
            return QPointF(*pos) if pos else None

        if "След" in layers:
            last = None
            for i, a in enumerate(trail):
                v = point(a)
                if v and last:
                    col = QColor(self.color)
                    col.setAlpha(int(245*(i+1)/len(trail)))
                    p.setPen(QPen(col, 1.8))
                    p.drawLine(last, v)
                last = v
        if snap:
            if "План" in layers:
                last = center
                p.setPen(QPen(QColor("#ffd166"), 1.4, Qt.PenStyle.DashLine))
                for a in snap["route"]:
                    dest = point(a)
                    if dest:
                        p.drawLine(last, dest)
                        last = dest
            for tr in snap["tracks"]:
                v = point(tr["pos"])
                if not v:
                    continue
                r = tr["box"][2]/2+5
                if "Треки" in layers:
                    p.setPen(QPen(QColor("#72d8ff"), 1))
                    p.drawRect(*tr["box"])
                    p.drawText(v+QPointF(r, -r), str(tr["id"]))
                if tr["id"] == snap["target"]:
                    if "Цель" in layers:
                        p.setPen(QPen(QColor("#3ddc97"), 1.5))
                        p.drawEllipse(v, r, r)
                    if "Ошибка" in layers:
                        p.setPen(QPen(QColor("#ff647c"), 1.8))
                        p.drawLine(center, v)
                    pred = point(tr["future"])
                    if pred and "Прогноз" in layers and c["predict"]:
                        p.setPen(Qt.PenStyle.NoPen)
                        p.setBrush(QColor(255, 209, 102, 120))
                        p.drawEllipse(pred, 4, 4)
                        p.setBrush(Qt.BrushStyle.NoBrush)
        if marker is not None and "События" in layers:
            p.setPen(QPen(QColor("#3ddc97" if marker else "#ff647c"), 2))
            p.drawEllipse(center, 9, 9)
        p.setPen(QPen(QColor("#f0f6ff"), 1.3))
        p.drawLine(315, 180, 325, 180)
        p.drawLine(320, 175, 320, 185)
        p.end()
        if layer is not None:
            ctx = self.ctx
            d = self.devicePixelRatioF()
            self.overlay.write(layer.constBits())
            self.overlay.use(1)
            self.vao.render(vertices=3)
            ctx.viewport = (0, 0, round(self.width()*d), round(self.height()*d))

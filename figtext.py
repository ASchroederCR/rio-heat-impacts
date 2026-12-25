"""Figure text that fills the width: wraps only where the next word would pass the right margin."""
from matplotlib import rcParams


def fill(f, x, y, s, right=.98, **kw):
    old = f.dpi; f.set_dpi(rcParams["savefig.dpi"])      # measure at the resolution the file is saved at
    r = f.canvas.get_renderer(); room = (right-x)*f.bbox.width; t = f.text(x, y, "", **kw); lines, cur = [], ""
    for w in s.split():
        t.set_text(f"{cur} {w}".strip())
        if cur and t.get_window_extent(r).width > room: lines.append(cur); cur = w
        else: cur = t.get_text()
    t.set_text("\n".join(lines+[cur])); f.set_dpi(old); return t

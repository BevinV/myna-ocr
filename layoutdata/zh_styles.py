"""More Chinese page styles for zh_pages: the page kinds where the layout model still fails on Chinese documents
(OmniDocBench diagnosis, 2026-11-20): multi-column prose taken for a table, blocks merged across narrow columns,
chart text leaking into the body, option rows ("A. … B. … C. …") read as table rows.

    news    4-6 narrow columns, articles whose headline spans their columns, column rules
    slide   landscape page, big title, bullet list, chart or picture beside it
    exam    numbered questions, option rows spaced like table cells, fill-in blanks, small ruled key-value tables
    report  a narrow sidebar (analyst, key data) beside the main column; charts with axis text inside, their caption
            above ("图表1：…") and source line below ("资料来源：…"); rating-definition table
    mag     two or three columns with a pull quote and a shaded sidebar box
    math    textbook / exam math: prose with inline formulas, display formulas centred on their own line (numbered or not),
            "解：" solution lines (2026-11-21: the zh layout model folded formula lines into paragraphs)

Each compose_<style>(rng, W, H) returns a zh_pages.Page with its boxes and DocLayNet classes.  Page sizes: slides are
landscape, the others portrait (W, H given by the caller; slide swaps them)."""
from . import zh_pages as Z
FORMULA = 3   # DocLayNet Formula (WordGraph class Formula -> equation block)
from .zh_pages import CAPTION, FOOTER, FOOTNOTE, HEADER, LIST, PICTURE, SECTION, TABLE, TEXT, TITLE, font, ink_box


def _para(rng, lo=20, hi=400):
    paras = Z._W["paras"]
    for _ in range(20):
        t = rng.choice(paras)
        if lo <= len(t):
            return t[:hi]
    return rng.choice(paras)


def _snip(rng, lo, hi):
    return rng.choice(Z._W["paras"])[: rng.randint(lo, hi)]


def _fonts(rng):
    names = Z._W["fonts"]
    body = rng.choice([n for n in Z.BODY_FONTS if n in names])
    head = rng.choice([n for n in Z.HEAD_FONTS if n in names])
    return body, head


def _block(p, text, f, x0, x1, lh, c, indent=0, justify=True, center=False, max_lines=None):
    """Draw text as one block at p.y within [x0, x1]; returns False when nothing fits above p.bottom."""
    ls = p.lines(text, f, x0, x1, indent=indent)
    room = int((p.bottom - p.y) // lh)
    if room < 1:
        return False
    n = min(len(ls), room, max_lines or len(ls))
    y0, y1 = p.draw_lines(ls[:n], f, x0, x1, lh, indent=indent, justify=justify, center=center)
    p.add(ink_box(p.img, [x0, y0, x1, y1]), c)
    return True


def _chart(p, rng, box, f):
    """A chart with text inside (axis ticks, legend, data labels): all of it belongs to the Picture."""
    x0, y0, x1, y1 = box
    ax0, ay1 = x0 + (x1 - x0) * 0.14, y1 - (y1 - y0) * 0.16
    ax1, ay0 = x1 - (x1 - x0) * 0.04, y0 + (y1 - y0) * 0.12
    p.dr.line([(ax0, ay0), (ax0, ay1), (ax1, ay1)], fill=p.ink, width=2)
    n = rng.randint(4, 9)
    hi = rng.choice([100, 500, 1000, 50, 20])
    for k in range(5):   # y ticks
        y = ay1 - (ay1 - ay0) * k / 4
        t = f"{hi * k // 4}" if rng.random() < 0.7 else f"{25 * k}%"
        p.dr.text((x0 + 2, y - f.size / 2), t, font=f, fill=p.ink)
        if rng.random() < 0.5:
            p.dr.line([(ax0, y), (ax1, y)], fill=200, width=1)
    yr = rng.randint(2010, 2020)
    for k in range(n):   # x ticks
        x = ax0 + (ax1 - ax0) * (k + 0.5) / n
        t = rng.choice([f"{yr + k}", f"{yr + k}A", f"{k + 1}月", f"Q{k % 4 + 1}"])
        p.dr.text((x - f.getlength(t) / 2, ay1 + 4), t, font=f, fill=p.ink)
        h = (ay1 - ay0) * rng.uniform(0.1, 0.9)
        if rng.random() < 0.6:
            w = (ax1 - ax0) / n / 3
            p.dr.rectangle([x - w, ay1 - h, x + w, ay1], fill=int(rng.uniform(70, 190)))
            if rng.random() < 0.4:
                t = f"{rng.uniform(0, hi):.1f}"
                p.dr.text((x - f.getlength(t) / 2, ay1 - h - f.size - 2), t, font=f, fill=p.ink)
    if rng.random() < 0.7:   # legend
        t = _snip(rng, 2, 6)
        lx = ax0 + (ax1 - ax0) * rng.uniform(0.05, 0.5)
        p.dr.rectangle([lx, y0 + 4, lx + f.size, y0 + 4 + f.size * 0.8], fill=120)
        p.dr.text((lx + f.size * 1.3, y0 + 2), t, font=f, fill=p.ink)


def _header_footer(p, rng, bodyn, bs, W, H):
    if rng.random() < 0.75:
        hf = font(bodyn, int(bs * 0.8))
        t = _snip(rng, 6, 18)
        y = int(p.top * rng.uniform(0.35, 0.6))
        x = p.left if rng.random() < 0.5 else p.right - hf.getlength(t)
        p.dr.text((x, y), t, font=hf, fill=p.ink)
        p.add(ink_box(p.img, [x - 2, y - 2, x + hf.getlength(t) + 2, y + int(bs * 1.2)]), HEADER)
        if rng.random() < 0.6:
            p.dr.line([(p.left, y + int(bs * 1.3)), (p.right, y + int(bs * 1.3))], fill=p.ink, width=2)
    if rng.random() < 0.75:
        ff = font(bodyn, int(bs * 0.75))
        t = rng.choice([f"{rng.randint(1, 300)}", f"第{rng.randint(1, 300)}页", f"- {rng.randint(1, 300)} -", _snip(rng, 8, 20)])
        y = int((p.bottom + H) / 2)
        x = (W - ff.getlength(t)) / 2
        p.dr.text((x, y), t, font=ff, fill=p.ink)
        p.add(ink_box(p.img, [x - 2, y - 2, x + ff.getlength(t) + 2, y + int(bs * 1.2)]), FOOTER)


# ---------------------------------------------------------------------------------------------- newspaper
def compose_news(rng, W, H):
    p = Z.Page(rng, W, H)
    bodyn, headn = _fonts(rng)
    m = int(W * rng.uniform(0.04, 0.06))
    p.left, p.right = m, W - m
    p.top, p.bottom = int(H * rng.uniform(0.04, 0.07)), int(H * rng.uniform(0.94, 0.97))
    ncol = rng.randint(4, 6)
    gap = int(W * rng.uniform(0.012, 0.022))
    cw = (p.right - p.left - (ncol - 1) * gap) / ncol
    cols = [(p.left + k * (cw + gap), p.left + k * (cw + gap) + cw) for k in range(ncol)]
    bs = int(rng.uniform(17, 23) * W / 1654)
    body = font(bodyn, bs)
    lh = int(bs * rng.uniform(1.25, 1.5))
    rules = rng.random() < 0.6
    if rng.random() < 0.6:   # masthead / page title
        tf = font(headn, int(bs * rng.uniform(2.4, 3.4)), bold=True)
        p.y = p.top
        _block(p, _snip(rng, 4, 12), tf, p.left, p.right, int(tf.size * 1.3), TITLE, justify=False, center=rng.random() < 0.5)
        p.dr.line([(p.left, p.y + 4), (p.right, p.y + 4)], fill=p.ink, width=3)
        p.top = p.y + int(lh * 0.8)
    if rng.random() < 0.5:
        ff = font(bodyn, int(bs * 0.85))
        t = rng.choice([f"第{rng.randint(1, 24)}版", f"{rng.randint(1, 24)}", _snip(rng, 6, 14)])
        y = int((p.bottom + H) / 2 - ff.size / 2)
        p.dr.text((p.left, y), t, font=ff, fill=p.ink)
        p.add(ink_box(p.img, [p.left - 2, y - 2, p.left + ff.getlength(t) + 2, y + int(ff.size * 1.3)]), FOOTER)
    # horizontal bands of articles; each article spans a run of columns
    y = p.top
    while y < p.bottom - 6 * lh:
        bh = int((p.bottom - p.top) * rng.uniform(0.25, 0.55))
        yb = min(p.bottom, y + bh)
        k = 0
        while k < ncol:
            span = min(ncol - k, rng.choice([1, 2, 2, 3, 3, 4]))
            ax0, ax1 = cols[k][0], cols[k + span - 1][1]
            p.y = y
            hf = font(headn, int(bs * rng.uniform(1.4, 2.2)), bold=True)
            p.bottom, keep = yb, p.bottom
            if rng.random() < 0.85:
                _block(p, _snip(rng, 6, 22), hf, ax0, ax1, int(hf.size * 1.25), SECTION, justify=False, max_lines=2)
                p.y += int(lh * 0.3)
                if rng.random() < 0.3:   # sub-headline
                    sf = font(bodyn, int(bs * 1.15))
                    _block(p, _snip(rng, 8, 30), sf, ax0, ax1, int(sf.size * 1.35), SECTION, justify=False, max_lines=2)
                    p.y += int(lh * 0.3)
            ytext = p.y
            for c in range(k, k + span):   # body text flows down each column of the article
                c0, c1 = cols[c]
                p.y = ytext
                if c == k and rng.random() < 0.25 and span >= 2:   # a photo at the top of the first column
                    ph = int((c1 - c0) * rng.uniform(0.6, 1.0))
                    if p.y + ph + 3 * lh < p.bottom:
                        Z.draw_figure(p, rng, [c0, p.y, c1, p.y + ph]); p.add([c0, p.y, c1, p.y + ph], PICTURE)
                        p.y += ph + int(lh * 0.3)
                        cf = font(bodyn, int(bs * 0.85))
                        _block(p, _snip(rng, 8, 30), cf, c0, c1, int(cf.size * 1.3), CAPTION, max_lines=2)
                        p.y += int(lh * 0.3)
                while p.y + lh <= p.bottom:
                    if not _block(p, _para(rng), body, c0, c1, lh, TEXT, indent=2 * bs):
                        break
                    p.y += int(lh * rng.uniform(0.0, 0.4))
                if rules and c < ncol - 1 and c < k + span - 1:
                    xm = (c1 + cols[c + 1][0]) / 2
                    p.dr.line([(xm, ytext), (xm, yb - lh * 0.3)], fill=p.ink, width=1)
            if rules and k + span < ncol:
                xm = (ax1 + cols[k + span][0]) / 2
                p.dr.line([(xm, y), (xm, yb)], fill=p.ink, width=2)
            p.bottom = keep
            k += span
        y = yb + int(lh * 0.6)
        if y < p.bottom - 6 * lh:
            p.dr.line([(p.left, y - lh * 0.3), (p.right, y - lh * 0.3)], fill=p.ink, width=2)
    return p


# ---------------------------------------------------------------------------------------------- slides
def compose_slide(rng, W, H):
    W, H = max(W, H), min(W, H)
    H = int(W * rng.uniform(0.56, 0.75))
    p = Z.Page(rng, W, H)
    from PIL import Image, ImageDraw
    bg = int(rng.uniform(200, 255))
    p.img = Image.new("L", (W, H), bg)
    p.dr = ImageDraw.Draw(p.img)
    p.ink = int(rng.uniform(0, 70)) if bg > 150 else 255
    bodyn, headn = _fonts(rng)
    m = int(W * rng.uniform(0.05, 0.08))
    p.left, p.right, p.top, p.bottom = m, W - m, int(H * 0.07), int(H * 0.92)
    bs = int(rng.uniform(34, 48) * W / 1654)
    if rng.random() < 0.5:   # title bar
        p.dr.rectangle([0, 0, W, int(H * 0.17)], fill=int(rng.uniform(60, 180)))
    tf = font(headn, int(bs * rng.uniform(1.4, 1.9)), bold=True)
    p.y = p.top
    _block(p, _snip(rng, 6, 20), tf, p.left, p.right, int(tf.size * 1.25), TITLE, justify=False, center=rng.random() < 0.4, max_lines=2)
    p.y += int(bs * 0.8)
    split = rng.random() < 0.55
    xl1 = p.left + (p.right - p.left) * (rng.uniform(0.5, 0.6) if split else 1.0)
    body = font(bodyn, bs)
    lh = int(bs * rng.uniform(1.35, 1.7))
    ytop = p.y
    marker = rng.choice(["●", "■", "◆", "▶", "{}.", "{}、", "√"])
    for i in range(rng.randint(2, 6)):
        t = (marker.format(i + 1) if "{}" in marker else marker) + " " + _snip(rng, 6, 40)
        if not _block(p, t, body, p.left, xl1, lh, LIST, justify=False, max_lines=3):
            break
        p.y += int(lh * 0.35)
    if split:
        x0, x1 = xl1 + (p.right - p.left) * 0.04, p.right
        y1 = min(p.bottom, ytop + int((x1 - x0) * rng.uniform(0.55, 0.85)))
        if y1 - ytop > 4 * bs:
            if rng.random() < 0.7:
                _chart(p, rng, [x0, ytop, x1, y1], font(bodyn, int(bs * 0.5)))
            else:
                Z.draw_figure(p, rng, [x0, ytop, x1, y1])
            p.add([x0, ytop, x1, y1], PICTURE)
    if rng.random() < 0.6:
        ff = font(bodyn, int(bs * 0.5))
        t = rng.choice([f"{rng.randint(1, 60)}", _snip(rng, 4, 12)])
        x, y = p.right - ff.getlength(t), int(H * 0.95)
        p.dr.text((x, y), t, font=ff, fill=p.ink if bg > 150 else 255)
        p.add(ink_box(p.img, [x - 2, y - 2, x + ff.getlength(t) + 2, y + int(ff.size * 1.3)]), FOOTER)
    return p


# ---------------------------------------------------------------------------------------------- exam paper
def compose_exam(rng, W, H):
    p = Z.Page(rng, W, H)
    bodyn, headn = _fonts(rng)
    ncol = rng.choices([1, 2], [0.7, 0.3])[0]
    gap = int(W * 0.04)
    cw = (p.right - p.left - (ncol - 1) * gap) / ncol
    cols = [(p.left + k * (cw + gap), p.left + k * (cw + gap) + cw) for k in range(ncol)]
    bs = int(rng.uniform(22, 30) * W / 1654)
    body = font(bodyn, bs)
    lh = int(bs * rng.uniform(1.5, 1.9))
    _header_footer(p, rng, bodyn, bs, W, H)
    p.y = p.top
    if rng.random() < 0.6:
        tf = font(headn, int(bs * rng.uniform(1.3, 1.7)), bold=True)
        _block(p, _snip(rng, 8, 24), tf, p.left, p.right, int(tf.size * 1.4), TITLE, center=True, justify=False)
        p.y += int(lh * 0.5)
    ytop = p.y
    q = rng.randint(1, 20)
    for ci, (c0, c1) in enumerate(cols):
        p.y = ytop
        while p.y + 3 * lh < p.bottom:
            kind = rng.choices(["q", "sec", "opts", "kv", "blank"], [0.4, 0.1, 0.25, 0.12, 0.13])[0]
            if kind == "sec":
                sf = font(headn, int(bs * 1.1), bold=True)
                t = rng.choice(["一、", "二、", "三、", "四、", "五、"]) + rng.choice(["选择题", "填空题", "解答题", "阅读理解", "计算题"]) + \
                    rng.choice(["", f"（本题共{rng.randint(2, 12)}小题，每小题{rng.randint(2, 10)}分）"])
                _block(p, t, sf, c0, c1, int(sf.size * 1.5), SECTION, justify=False)
            elif kind == "q":
                _block(p, f"{q}．" + _snip(rng, 20, 120), body, c0, c1, lh, LIST if rng.random() < 0.5 else TEXT)
                q += 1
            elif kind == "opts":   # option rows: aligned like table cells, but they are text
                _block(p, f"{q}．" + _snip(rng, 10, 60), body, c0, c1, lh, LIST if rng.random() < 0.5 else TEXT)
                q += 1
                per = rng.choice([4, 2, 1]) if (c1 - c0) > 30 * bs else rng.choice([2, 1])
                opts = [f"{L}．" + _snip(rng, 1, 10) for L in "ABCD"]
                y0 = p.y
                for r in range(0, 4, per):
                    if p.y + lh > p.bottom:
                        break
                    for j in range(per):
                        x = c0 + bs * 2 + (c1 - c0 - bs * 2) * j / per
                        p.dr.text((x, p.y), opts[r + j], font=body, fill=p.ink)
                    p.y += lh
                if p.y > y0:
                    p.add(ink_box(p.img, [c0, y0, c1, p.y]), TEXT)
            elif kind == "blank":
                t = _snip(rng, 4, 20) + "________" + _snip(rng, 2, 12) + "________" + "。"
                _block(p, f"{q}．" + t, body, c0, c1, lh, TEXT); q += 1
            elif kind == "kv":   # small ruled key-value table (2 or 3 rows)
                tf = font(bodyn, int(bs * 0.9))
                nr, nc = rng.choice([2, 2, 3]), rng.randint(3, 7)
                rh = int(tf.size * 1.9)
                if p.y + rh * nr + lh > p.bottom:
                    break
                keys = [rng.choice(["日期", "姓名", "温度/℃", "次数", "票数", "时间/s", "质量/g", "x", "y", "成绩"]) for _ in range(nr)]
                cw_ = (c1 - c0) * rng.uniform(0.6, 1.0) / nc
                xs = [c0 + j * cw_ for j in range(nc + 1)]
                y0 = p.y
                for r in range(nr):
                    for j in range(nc):
                        t = keys[r] if j == 0 else rng.choice([f"{rng.randint(1, 99)}", f"{rng.uniform(0, 9):.1f}", _snip(rng, 1, 3), "", f"{rng.randint(1, 12)}月{rng.randint(1, 28)}日"])
                        p.dr.text((xs[j] + (cw_ - tf.getlength(t)) / 2, p.y + (rh - tf.size) / 2), t, font=tf, fill=p.ink)
                    p.y += rh
                for x in xs:
                    p.dr.line([(x, y0), (x, p.y)], fill=p.ink, width=2)
                for r in range(nr + 1):
                    p.dr.line([(xs[0], y0 + r * rh), (xs[-1], y0 + r * rh)], fill=p.ink, width=2)
                p.add([xs[0] - 2, y0 - 2, xs[-1] + 2, p.y + 2], TABLE)
            p.y += int(lh * rng.uniform(0.3, 0.9))
    return p


# ---------------------------------------------------------------------------------------------- research report
def compose_report(rng, W, H):
    p = Z.Page(rng, W, H)
    bodyn, headn = _fonts(rng)
    bs = int(rng.uniform(21, 27) * W / 1654)
    body = font(bodyn, bs)
    small = font(bodyn, int(bs * 0.8))
    lh = int(bs * rng.uniform(1.5, 1.8))
    _header_footer(p, rng, bodyn, bs, W, H)
    side = rng.random() < 0.6
    sw = (p.right - p.left) * rng.uniform(0.24, 0.3) if side else 0
    left_side = rng.random() < 0.5
    gap = int(W * 0.03)
    if side:
        sx0, sx1 = (p.left, p.left + sw) if left_side else (p.right - sw, p.right)
        mx0, mx1 = (p.left + sw + gap, p.right) if left_side else (p.left, p.right - sw - gap)
    else:
        mx0, mx1 = p.left, p.right
    p.y = p.top
    if rng.random() < 0.6:
        tf = font(headn, int(bs * rng.uniform(1.4, 1.9)), bold=True)
        _block(p, _snip(rng, 8, 28), tf, mx0, mx1, int(tf.size * 1.35), TITLE, justify=False)
        p.y += int(lh * 0.4)
    ytop = p.y
    if side:   # sidebar: analyst lines, a key-data mini table, related reports list
        p.y = ytop
        sl = int(small.size * 1.5)
        for _ in range(rng.randint(2, 4)):
            t = rng.choice(["分析师：", "执业证书编号：", "邮箱：", "联系人："]) + _snip(rng, 2, 10)
            _block(p, t, small, sx0, sx1, sl, TEXT, justify=False, max_lines=2)
        p.y += sl
        if rng.random() < 0.7:
            nr = rng.randint(3, 7)
            y0 = p.y
            p.dr.line([(sx0, y0), (sx1, y0)], fill=p.ink, width=2)
            for r in range(nr):
                k = rng.choice(["收盘价（元）", "总市值（亿元）", "流通股本", "52周最高/最低", "资产负债率", "市盈率", "每股净资产"])
                v = rng.choice([f"{rng.uniform(1, 300):.2f}", f"{rng.uniform(1, 90):.1f}%", f"{rng.randint(1, 9999):,}"])
                p.dr.text((sx0, p.y), k, font=small, fill=p.ink)
                p.dr.text((sx1 - small.getlength(v), p.y), v, font=small, fill=p.ink)
                p.y += sl
            p.dr.line([(sx0, p.y), (sx1, p.y)], fill=p.ink, width=2)
            p.add([sx0 - 2, y0 - 2, sx1 + 2, p.y + 2], TABLE)
            p.y += sl
        if rng.random() < 0.6:
            sf = font(headn, int(bs * 0.9), bold=True)
            _block(p, "相关研究", sf, sx0, sx1, sl, SECTION, justify=False)
            for i in range(rng.randint(2, 4)):
                _block(p, f"{i + 1}.《" + _snip(rng, 6, 18) + "》", small, sx0, sx1, sl, LIST, justify=False, max_lines=2)
    p.y = ytop
    sec = 0
    while p.y + 4 * lh < p.bottom:
        kind = rng.choices(["text", "sec", "chart", "rating"], [0.5, 0.15, 0.25, 0.1])[0]
        if kind == "sec":
            sec += 1
            sf = font(headn, int(bs * 1.15), bold=True)
            _block(p, f"{sec}、" + _snip(rng, 4, 16), sf, mx0, mx1, int(sf.size * 1.5), SECTION, justify=False)
        elif kind == "text":
            _block(p, _para(rng), body, mx0, mx1, lh, TEXT, indent=2 * bs)
        elif kind == "chart":
            chh = int((mx1 - mx0) * rng.uniform(0.3, 0.5))
            if p.y + chh + 3 * lh > p.bottom:
                break
            _block(p, f"图表{rng.randint(1, 40)}：" + _snip(rng, 6, 20), small, mx0, mx1, int(small.size * 1.5), CAPTION, justify=False)
            twin = rng.random() < 0.4
            boxes = [[mx0, p.y, (mx0 + mx1) / 2 - gap / 2, p.y + chh], [(mx0 + mx1) / 2 + gap / 2, p.y, mx1, p.y + chh]] if twin else [[mx0, p.y, mx1, p.y + chh]]
            for b in boxes:
                _chart(p, rng, b, font(bodyn, int(bs * 0.6)))
                p.add(b, PICTURE)
            p.y += chh + int(small.size * 0.4)
            _block(p, "资料来源：" + _snip(rng, 4, 16), small, mx0, mx1, int(small.size * 1.5), CAPTION if rng.random() < 0.5 else FOOTNOTE, justify=False)
        elif kind == "rating":
            sf = font(headn, int(bs * 1.0), bold=True)
            _block(p, rng.choice(["投资评级说明", "评级定义", "分析师声明"]), sf, mx0, mx1, int(sf.size * 1.5), SECTION, justify=False)
            nr = rng.randint(3, 6)
            rh = int(small.size * 1.9)
            if p.y + rh * nr > p.bottom:
                break
            y0 = p.y
            xs = [mx0, mx0 + (mx1 - mx0) * rng.uniform(0.18, 0.3), mx1]
            for r in range(nr):
                k = rng.choice(["买入", "增持", "中性", "减持", "卖出", "推荐", "谨慎推荐"])
                v = rng.choice(["相对沪深300指数涨幅", "股票投资回报"]) + rng.choice(["≥20%", "介于5%～20%", "介于-5%～5%", "≤-5%"])
                p.dr.text((xs[0] + small.size * 0.4, p.y + (rh - small.size) / 2), k, font=small, fill=p.ink)
                p.dr.text((xs[1] + small.size * 0.4, p.y + (rh - small.size) / 2), v, font=small, fill=p.ink)
                p.y += rh
            if rng.random() < 0.6:
                for x in xs:
                    p.dr.line([(x, y0), (x, p.y)], fill=p.ink, width=1)
            for r in range(nr + 1):
                p.dr.line([(xs[0], y0 + r * rh), (xs[-1], y0 + r * rh)], fill=p.ink, width=1)
            p.add([xs[0] - 2, y0 - 2, xs[-1] + 2, p.y + 2], TABLE)
        p.y += int(lh * rng.uniform(0.4, 0.9))
    return p


# ---------------------------------------------------------------------------------------------- magazine
def compose_mag(rng, W, H):
    p = Z.Page(rng, W, H)
    bodyn, headn = _fonts(rng)
    ncol = rng.choice([2, 3, 3])
    gap = int(W * rng.uniform(0.025, 0.04))
    cw = (p.right - p.left - (ncol - 1) * gap) / ncol
    cols = [(p.left + k * (cw + gap), p.left + k * (cw + gap) + cw) for k in range(ncol)]
    bs = int(rng.uniform(20, 26) * W / 1654)
    body = font(bodyn, bs)
    lh = int(bs * rng.uniform(1.45, 1.8))
    _header_footer(p, rng, bodyn, bs, W, H)
    p.y = p.top
    if rng.random() < 0.7:
        tf = font(headn, int(bs * rng.uniform(2.0, 3.0)), bold=True)
        _block(p, _snip(rng, 4, 16), tf, p.left, p.right, int(tf.size * 1.25), TITLE, justify=False)
        if rng.random() < 0.6:   # standfirst
            sf = font(bodyn, int(bs * 1.2))
            _block(p, _snip(rng, 20, 70), sf, p.left, p.right, int(sf.size * 1.5), TEXT, justify=False)
        p.y += int(lh * 0.6)
    ytop = p.y
    quote_col = rng.randrange(ncol) if rng.random() < 0.6 else -1
    box_col = rng.randrange(ncol) if rng.random() < 0.5 else -1
    for k, (c0, c1) in enumerate(cols):
        p.y = ytop
        while p.y + 2 * lh < p.bottom:
            r = rng.random()
            if k == quote_col and r < 0.15:
                qf = font(headn, int(bs * rng.uniform(1.4, 1.8)))
                p.dr.line([(c0, p.y), (c1, p.y)], fill=p.ink, width=3)
                p.y += int(lh * 0.4)
                _block(p, "“" + _snip(rng, 10, 36) + "”", qf, c0, c1, int(qf.size * 1.35), TEXT, justify=False, max_lines=4)
                p.dr.line([(c0, p.y + 4), (c1, p.y + 4)], fill=p.ink, width=3)
                quote_col = -1
            elif k == box_col and r < 0.2:
                y0 = p.y
                shade = int(rng.uniform(200, 230))
                lines = p.lines(_para(rng), body, c0 + bs, c1 - bs)[: max(2, int((p.bottom - p.y) // lh) - 2)]
                hgt = lh * (len(lines) + 1)
                p.dr.rectangle([c0, y0, c1, y0 + hgt], fill=shade)
                p.y += lh // 2
                ys, ye = p.draw_lines(lines, body, c0 + bs, c1 - bs, lh)
                p.add(ink_box(p.img, [c0 + bs, ys, c1 - bs, ye]), TEXT)
                p.y = y0 + hgt
                box_col = -1
            elif r < 0.25 and p.y + (c1 - c0) * 0.7 + 2 * lh < p.bottom:
                ph = int((c1 - c0) * rng.uniform(0.5, 0.8))
                Z.draw_figure(p, rng, [c0, p.y, c1, p.y + ph]); p.add([c0, p.y, c1, p.y + ph], PICTURE)
                p.y += ph + int(lh * 0.3)
                cf = font(bodyn, int(bs * 0.8))
                _block(p, _snip(rng, 6, 30), cf, c0, c1, int(cf.size * 1.4), CAPTION, max_lines=2)
            elif r < 0.33:
                sf = font(headn, int(bs * 1.2), bold=True)
                _block(p, _snip(rng, 4, 14), sf, c0, c1, int(sf.size * 1.4), SECTION, justify=False)
            else:
                if not _block(p, _para(rng), body, c0, c1, lh, TEXT, indent=2 * bs):
                    break
            p.y += int(lh * rng.uniform(0.3, 0.8))
    return p


# ---------------------------------------------------------------------------------------------- math (textbook / exam)
_V = "xyzabcmnkt"
_G = "αβθλμπφω"


def _term(rng):
    v = rng.choice(_V)
    return rng.choice([v, f"{rng.randint(2, 9)}{v}", f"{v}²", f"{rng.randint(2, 9)}{v}²", f"{v}³", f"√{v}", f"√{rng.randint(2, 30)}",
                       f"sin{v}", f"cos{v}", f"tan{rng.choice(_G)}", f"log₂{v}", f"lg{v}", f"e^{v}", f"{rng.choice(_G)}",
                       f"({v}+{rng.randint(1, 9)})", f"|{v}−{rng.randint(1, 9)}|", f"{v}₁", f"{v}ₙ", f"a_{rng.randint(1, 9)}",
                       f"{rng.randint(1, 9)}/{rng.randint(2, 9)}", f"{v}/{rng.randint(2, 9)}"])


def _expr(rng, lo=2, hi=5):
    n = rng.randint(lo, hi)
    t = _term(rng)
    for _ in range(n - 1):
        t += rng.choice(["+", "−", "·", "+", "−", "×", "÷"]) + _term(rng)
    return t


def _formula(rng):
    """A display formula as drawn text (Unicode math in a CJK font)."""
    k = rng.random()
    if k < 0.35:
        return f"{_expr(rng)} {rng.choice(['=', '≤', '≥', '<', '>', '≠', '≈'])} {_expr(rng, 1, 3)}"
    if k < 0.5:
        f = rng.choice("fgh")
        return f"{f}({rng.choice(_V)}) = {_expr(rng)}"
    if k < 0.62:
        return f"∑ {_expr(rng, 1, 3)} = {_expr(rng, 1, 2)}" if rng.random() < 0.5 else f"∫ {_expr(rng, 1, 3)} d{rng.choice(_V)} = {_expr(rng, 1, 2)}"
    if k < 0.74:
        return f"S△ABC = ½·{_term(rng)}·{_term(rng)}" if rng.random() < 0.5 else f"lim {_expr(rng, 1, 3)} = {rng.randint(0, 9)}"
    if k < 0.86:
        return f"{{ {_expr(rng, 1, 3)} = {rng.randint(0, 20)},  {_expr(rng, 1, 3)} = {rng.randint(0, 20)}"
    return f"{_expr(rng, 1, 2)} = {_expr(rng, 1, 3)} = {_expr(rng, 1, 2)}"


def _inline(rng, text):
    """Prose with a few inline formulas put in (设 x²+1=0 …)."""
    out, cut = "", 0
    for _ in range(rng.randint(1, 3)):
        if cut >= len(text):
            break
        j = rng.randint(cut, min(len(text), cut + 40))
        out += text[cut:j] + rng.choice(["设", "若", "已知", "当", "则", "其中", ""]) + _expr(rng, 1, 3) + rng.choice(["，", "，", "。", "时，", ""])
        cut = j
    return out + text[cut:]


def compose_math(rng, W, H):
    p = Z.Page(rng, W, H)
    bodyn, headn = _fonts(rng)
    ncol = rng.choices([1, 2], [0.75, 0.25])[0]
    gap = int(W * 0.04)
    cw = (p.right - p.left - (ncol - 1) * gap) / ncol
    cols = [(p.left + k * (cw + gap), p.left + k * (cw + gap) + cw) for k in range(ncol)]
    bs = int(rng.uniform(22, 30) * W / 1654)
    body = font(bodyn, bs)
    mf = font(bodyn, int(bs * rng.uniform(1.0, 1.2)))
    lh = int(bs * rng.uniform(1.5, 1.9))
    _header_footer(p, rng, bodyn, bs, W, H)
    p.y = p.top
    if rng.random() < 0.4:
        tf = font(headn, int(bs * rng.uniform(1.3, 1.7)), bold=True)
        _block(p, _snip(rng, 6, 20), tf, p.left, p.right, int(tf.size * 1.4), TITLE, center=True, justify=False)
        p.y += int(lh * 0.5)
    ytop = p.y
    q = rng.randint(1, 20)
    eq = 1
    numbered = rng.random() < 0.5
    for c0, c1 in cols:
        p.y = ytop
        while p.y + 3 * lh < p.bottom:
            kind = rng.choices(["prose", "display", "sec", "sol", "q"], [0.36, 0.2, 0.08, 0.18, 0.18])[0]
            if kind == "prose":
                _block(p, _inline(rng, _para(rng, 30, 220)), body, c0, c1, lh, TEXT, indent=2 * bs)
            elif kind == "q":
                _block(p, f"{q}．" + _inline(rng, _snip(rng, 15, 90)), body, c0, c1, lh, LIST if rng.random() < 0.4 else TEXT)
                q += 1
            elif kind == "sol":
                _block(p, rng.choice(["解：", "证明：", "【解析】", "解析："]) + _inline(rng, _snip(rng, 15, 100)), body, c0, c1, lh, TEXT)
            elif kind == "sec":
                sf = font(headn, int(bs * 1.15), bold=True)
                t = rng.choice(["一、", "二、", "三、", "§1.", "例1", "例2", "定理", "习题"]) + _snip(rng, 3, 12)
                _block(p, t, sf, c0, c1, int(sf.size * 1.5), SECTION, justify=False)
            else:   # one to three display formulas, each its own centred block (the equation number goes with it)
                for _ in range(rng.choice([1, 1, 1, 2, 3])):
                    if p.y + lh * 1.4 > p.bottom:
                        break
                    t = _formula(rng)
                    p.y += int(lh * 0.2)
                    y0 = p.y
                    w = mf.getlength(t)
                    x = c0 + max(0.0, (c1 - c0 - w) / 2)
                    p.dr.text((x, p.y), t, font=mf, fill=p.ink)
                    p.textlines.append((t, x, x + w, p.y, mf))
                    xb = x + w
                    if numbered:
                        nt = f"({eq})"; eq += 1
                        nx = c1 - mf.getlength(nt)
                        p.dr.text((nx, p.y), nt, font=mf, fill=p.ink)
                        xb = c1
                    p.y += int(lh * 1.2)
                    p.add(ink_box(p.img, [x - 2, y0, xb + 2, p.y]), FORMULA)
            p.y += int(lh * rng.uniform(0.3, 0.8))
    return p


STYLES = {"news": compose_news, "slide": compose_slide, "exam": compose_exam, "report": compose_report, "mag": compose_mag, "math": compose_math}

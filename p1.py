import sys, time
import numpy as np
from PIL import Image, ImageDraw, ImageFont

# settings 
CW, CH = 7, 14       # size of one digit cell in pixels (keep CH = 2 * CW)
C, R = 140, 70       # grid size in cells (columns, rows) -> keep C*CW == R*CH for a square picture
BG = 0.18            # brightness of the colored tile behind each digit (0 = black)
SPEED = 0.5          # animation speed (1.0 = fast, 0.5 = medium, 0.2 = calm)
INTRO = 3.0          # seconds the galaxy takes to appear from black (0 = no intro)
N_DISK, N_BULGE = 90000, 12000   # number of stars
V_FLAT = 1.0         # circular speed of the flat part of the rotation curve
CORE = 0.15          # radius where the rotation curve turns flat
PATTERN = 0.70       # spin speed of the spiral arms (slower than inner stars, like in reality)
PITCH = 0.35         # how tightly wound the arms are (radians, smaller = tighter)
TILT = 1.0           # viewing angle in radians (0 = face-on, 1.57 = edge-on)
ROLL = -0.6          # starting rotation of the picture on screen
ROLL_DRIFT = 0.03    # the camera slowly circles the galaxy (radians per second, 0 = fixed)
TILT_SWAY = 0.22     # how far the viewing angle rocks back and forth
SMOOTH = 0.03        # temporal smoothing in simulation seconds (higher = softer, lower = crisper)
WARM = np.array([1.00, 0.80, 0.42], dtype=np.float32)   # old stars: bulge and core
COOL = np.array([0.38, 0.58, 1.00], dtype=np.float32)   # young stars: spiral arms

rng = np.random.default_rng(1889)

#build the stars 
r = rng.gamma(2.0, 0.27, N_DISK * 2)            
r = r[(r > 0.02) & (r < 1.5)][:N_DISK]
nd = len(r)
d_th = rng.random(nd) * 2 * np.pi
d_z = rng.normal(0, 1, nd) * (0.025 + 0.03 * r)   

b = rng.normal(0, 0.085, (N_BULGE, 3))             # round bulge
b_r = np.hypot(b[:, 0], b[:, 1]) + 1e-4
b_th = np.arctan2(b[:, 1], b[:, 0])

R0 = np.concatenate([r, b_r]).astype(np.float32) # orbit radius
TH0 = np.concatenate([d_th, b_th]).astype(np.float32) # starting angle
Z = np.concatenate([d_z, b[:, 2]]).astype(np.float32)     
BULGE = np.concatenate([np.zeros(nd, bool), np.ones(N_BULGE, bool)])
N = len(R0)

OM = (V_FLAT / np.sqrt(R0 ** 2 + CORE ** 2) * (1 + 0.03 * rng.normal(size=N))).astype(np.float32)
ECC = np.abs(rng.normal(0.03, 0.02, N)).astype(np.float32)     
KAP = (1.4 * OM).astype(np.float32)                          
EPH = (rng.random(N) * 2 * np.pi).astype(np.float32)
LUM = rng.lognormal(0, 0.5, N).astype(np.float32)# some stars are brighter

LNR = np.log(R0) / np.tan(PITCH)
ARMF = np.where(BULGE, 0.0, np.clip(R0 / 0.25, 0, 1)).astype(np.float32)   # no arms in the core
BASE = np.where(BULGE, 1.0, 0.12).astype(np.float32)
AMP = (4.5 * ARMF).astype(np.float32)
HUE0 = np.where(BULGE, 0.0, 0.30 + 0.2 * R0).astype(np.float32)
HAMP = np.where(BULGE, 0.0, 0.6).astype(np.float32)

SC = 0.34 * min(C * CW, R * CH) # world units -> pixels
WPX, HPX = C * CW, R * CH


try:
    from matplotlib import font_manager
    fp = font_manager.findfont(font_manager.FontProperties(family='DejaVu Sans Mono', weight='bold'))
    font = ImageFont.truetype(fp, int(CW * 1.66))
except Exception:
    font = ImageFont.load_default()
MASK = np.zeros((10, CH, CW), dtype=np.float32)
for d in range(10):
    im = Image.new('L', (CW, CH), 0)
    ImageDraw.Draw(im).text((CW / 2, CH / 2), str(d), fill=255, font=font, anchor='mm')
    MASK[d] = np.asarray(im, dtype=np.float32) / 255

PW, PH = C + 2, R + 2  # padded grid size used for counting stars
TILE = ((BG + (1 - BG) * MASK) * 255).astype(np.float32)   # digit + colored tile, ready to multiply by color


cc, rr = np.meshgrid(np.arange(C, dtype=np.float32), np.arange(R, dtype=np.float32))
PHASE = rng.random((R, C)).astype(np.float32) * 6.2832
BGSTARS = ((rng.random((R, C)) < 0.012) * (0.15 + 0.3 * rng.random((R, C)))).astype(np.float32)
dist = np.hypot((cc - C / 2) / (C / 2), (rr - R / 2) / (R / 2))
THR = 0.7 * dist / dist.max() + 0.3 * rng.random((R, C)).astype(np.float32)
THR /= THR.max()
IDX = np.arange(R * C).reshape(R, C)

state = {'ref': None, 'sm': None, 'd': None, 't': None}

def frame(t, tr=1e9):
    #where every star is right now?
    th = TH0 + OM * t
    rs = R0 * (1 + ECC * np.sin(KAP * t + EPH))
    x, yy = rs * np.cos(th), rs * np.sin(th)
    tilt = TILT + TILT_SWAY * np.sin(0.16 * t)
    roll = ROLL + ROLL_DRIFT * t
    cR, sR = np.cos(roll), np.sin(roll)
    y = yy * np.cos(tilt) - Z * np.sin(tilt)
    X = (x * cR - y * sR) * SC + WPX / 2
    Y = (x * sR + y * cR) * SC + HPX / 2

    #spiral density wave: stars are brighter while passing through an arm 
    arm = (0.5 + 0.5 * np.cos(2 * (th - PATTERN * t) + 2 * LNR)) ** 3
    w = LUM * (BASE + AMP * arm)
    h = np.clip(HUE0 + HAMP * arm * ARMF, 0, 1)

    #pread each star over the 4 nearest cells (sub-cell smooth motion)
    # the grid has a 1-cell margin, so off-screen stars just land in the margin: no masks needed!
    fx = np.clip(X * (1 / CW) - 0.5, -1.0, C - 1.001)
    fy = np.clip(Y * (1 / CH) - 0.5, -1.0, R - 1.001)
    x0, y0 = np.floor(fx), np.floor(fy)
    tx, ty = fx - x0, fy - y0
    base = ((y0 + 1) * PW + (x0 + 1)).astype(np.int32)
    wh = w * h
    dens = np.zeros(PW * PH, np.float32)
    hs = np.zeros(PW * PH, np.float32)
    for off, k in ((0, (1 - tx) * (1 - ty)), (1, tx * (1 - ty)), (PW, (1 - tx) * ty), (PW + 1, tx * ty)):
        ids = base + off
        dens += np.bincount(ids, w * k, minlength=PW * PH)
        hs += np.bincount(ids, wh * k, minlength=PW * PH)
    dens = dens.reshape(PH, PW)[1:-1, 1:-1]
    hs = hs.reshape(PH, PW)[1:-1, 1:-1]

    if state['ref'] is None:
        state['ref'] = np.percentile(dens, 97) + 1e-6
    v = np.clip(np.log1p(6 * dens / state['ref']) / np.log1p(6 * 2.5), 0, 1)
    dt = 1e9 if state['t'] is None else t - state['t']
    state['t'] = t
    a = 1.0 if dt <= 0 or state['sm'] is None else 1 - np.exp(-dt / SMOOTH)
    state['sm'] = v if state['sm'] is None else state['sm'] + a * (v - state['sm'])
    v = state['sm']
    hue = np.where(dens > 0, hs / (dens + 1e-9), 0.9)

    vt = np.clip(v + BGSTARS, 0, 1)
    v9 = vt * 9
    d = np.clip(np.rint(v9), 0, 9).astype(np.int32)
    if state['d'] is not None:                                  
        d = np.where(np.abs(v9 - state['d']) < 0.8, state['d'], d)
    state['d'] = d
    bright = np.clip(vt + (0.05 + 0.10 * (BGSTARS > 0)) * np.sin(t * 1.5 + PHASE) * (vt > 0.03), 0, 1) # twinkle (color only)

    tint = WARM + (COOL - WARM) * hue[..., None]
    col = tint * (1.25 * bright ** 0.6)[..., None]
    col = col + (1 - col) * (0.55 * bright ** 4)[..., None] #white-hot glow in dense parts
    col = np.clip(col, 0, 1).astype(np.float32)

    if INTRO > 0 and tr < INTRO + 1:
        p = min(tr / INTRO, 1.0) * 1.25
        ap = np.clip((p - THR) / 0.25, 0, 1)
        d = np.where(ap < 1, (IDX * 31 + int(tr * 14) * 17 + (IDX >> 3)) % 10, d) #digits scramble, then settle
        col = col * (ap ** 1.5)[..., None]

    g = TILE[d].transpose(0, 2, 1, 3) # glyph pixels: rows, cell-rows, cols, cell-cols
    out = np.empty((R, CH, C, CW, 3), np.uint8)
    for k in range(3):
        np.multiply(g, col[:, None, :, None, k], out=out[..., k], casting='unsafe')
    return out.reshape(R * CH, C * CW, 3)

# run:) 
if '--gif' in sys.argv:
    out = sys.argv[sys.argv.index('--gif') + 1]
    FPS, SECS = 20, INTRO + 8
    def gen():
        for i in range(int(SECS * FPS)):
            yield Image.fromarray(frame(i / FPS * SPEED, i / FPS)).resize((WPX // 2, HPX // 2), Image.LANCZOS)   # half size keeps the GIF small
    it = gen()
    first = next(it)
    first.save(out, save_all=True, append_images=it, duration=1000 // FPS, loop=0)
    print('saved', out)
else:
    import matplotlib.pyplot as plt
    import matplotlib.animation as anim
    fig = plt.figure(figsize=(WPX / 100, HPX / 100), dpi=100, facecolor='black')#1 image pixel = 1 screen pixel
    try:
        fig.canvas.manager.toolbar_visible = False
    except Exception:
        pass
    ax = fig.add_axes([0, 0, 1, 1]); ax.axis('off')
    im = ax.imshow(frame(0, 0), interpolation='nearest')
    t0 = time.perf_counter()
    def update(_):
        tr = time.perf_counter() - t0   #real clock: speed stays the same even if the PC is slow
        im.set_data(frame(tr * SPEED, tr))
        return [im]
    ani = anim.FuncAnimation(fig, update, interval=1, blit=True, cache_frame_data=False)
    plt.show()
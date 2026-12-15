"""Build one animated GIF per chapter program: a terminal running the module,
its real console output, then the figure it produced."""
import glob, sys
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
ROOT = Path(__file__).resolve().parent
OUT = ROOT / "gifs"; OUT.mkdir(exist_ok=True)
FIG = ROOT / "figures"
MONO = ImageFont.truetype(glob.glob("/usr/share/fonts/**/DejaVuSansMono.ttf", recursive=True)[0], 15)
MONO_B = ImageFont.truetype(glob.glob("/usr/share/fonts/**/DejaVuSansMono-Bold.ttf", recursive=True)[0], 15)
W, H = 960, 600
BG, FG, GREEN, BLUE, RED, GREY = (13, 17, 23), (220, 225, 230), (87, 200, 120), (110, 170, 255), (240, 90, 90), (120, 130, 140)
LOGS = {p.stem: p for p in sorted((ROOT / "logs").glob("ch*.txt"))}  # console output of each run
FIGS = {"ch01_02_diagrams": ["fig1_1", "fig2_2"], "ch03_label_flipping": ["fig3_1", "fig3_2"],
        "ch04_optimized_poisoning": ["fig4_1", "fig4_3"], "ch05_clean_label": ["fig5_1", "fig5_2"],
        "ch06_backdoor": ["fig6_1", "fig6_2"], "ch07_federated": ["fig7_1"], "ch08_text_llm": ["fig8_1"],
        "ch09_detection": ["fig9_1"], "ch10_robust": ["fig10_1"], "ch11_case_study": ["fig11_1"]}
MAXC, MAXL = 100, 26


def wrap(lines):
    out = []
    for l in lines:
        l = l.rstrip()
        if not l: continue
        out.append(l if len(l) <= MAXC else l[:MAXC - 3] + "...")
    return out


def frame(mod, cmd_chars, lines, status=None):
    im = Image.new("RGB", (W, H), BG); d = ImageDraw.Draw(im)
    d.rectangle([0, 0, W, 30], fill=(30, 36, 44))
    for i, c in enumerate([RED, (240, 190, 70), GREEN]):
        d.ellipse([12 + 22 * i, 9, 26 + 22 * i, 23], fill=c)
    d.text((W // 2 - 150, 7), f"data-poisoning-book : {mod}", font=MONO, fill=GREY)
    y = 44
    cmd = f"python -m dpbook.{mod}"
    d.text((14, y), "$", font=MONO_B, fill=GREEN)
    d.text((32, y), cmd[:cmd_chars] + ("█" if cmd_chars < len(cmd) else ""), font=MONO_B, fill=BLUE)
    y += 26
    for l in lines[-MAXL:]:
        d.text((14, y), l, font=MONO, fill=FG); y += 19
    if status:
        d.rectangle([0, H - 30, W, H], fill=(27, 94, 32))
        d.text((14, H - 24), status, font=MONO_B, fill=(255, 255, 255))
    return im


def fig_frame(path, mod):
    im = Image.new("RGB", (W, H), (255, 255, 255))
    f = Image.open(path).convert("RGB"); f.thumbnail((W - 40, H - 70))
    im.paste(f, ((W - f.width) // 2, 40 + (H - 70 - f.height) // 2))
    d = ImageDraw.Draw(im); d.rectangle([0, 0, W, 30], fill=(26, 75, 140))
    d.text((14, 7), f"{mod}  ->  out/figures/{path.name}", font=MONO_B, fill=(255, 255, 255))
    return im


def make(mod):
    lines = wrap(Path(LOGS[mod]).read_text(errors="ignore").split("\n"))
    frames, durs = [], []
    cmd = f"python -m dpbook.{mod}"
    for k in range(0, len(cmd) + 1, 3):
        frames.append(frame(mod, k, [])); durs.append(60)
    frames.append(frame(mod, len(cmd), [])); durs.append(500)
    step = max(1, len(lines) // 18)
    for k in range(step, len(lines) + step, step):
        frames.append(frame(mod, len(cmd), lines[:k])); durs.append(250)
    frames.append(frame(mod, len(cmd), lines, "done: results saved to out/results/, figures to out/figures/")); durs.append(1800)
    for pref in FIGS[mod]:
        p = sorted(FIG.glob(pref + "_*.png"))[0]
        frames.append(fig_frame(p, mod)); durs.append(2500)
    pal = [f.convert("P", palette=Image.ADAPTIVE, colors=128) for f in frames]
    out = OUT / f"{mod}.gif"
    pal[0].save(out, save_all=True, append_images=pal[1:], duration=durs, loop=0, optimize=True)
    return out


if __name__ == "__main__":
    for m in (sys.argv[1:] or LOGS):
        o = make(m); print(o.name, round(o.stat().st_size / 1e6, 2), "MB")

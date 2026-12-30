"""Draws every ADSL brand file from the pixel grids below: python docs/brand/build.py (needs Pillow)."""

from pathlib import Path

from PIL import Image

HERE = Path(__file__).resolve().parent
STATIC = HERE.parents[1] / "src/adsl/dashboard/static"
INK, WHITE, SKY, LIME, NOSE = "#1f2229", "#ffffff", "#8fc7ee", "#c8e05a", "#f2a0a8"
COLORS = {"K": INK, "W": WHITE, "E": LIME, "N": NOSE}

# The white blaze is a histogram: every column stands on the chin and together they draw a normal curve.
CAT = """
................
..K..........K..
..KK........KK..
..KKK......KKK..
..KKKKKKKKKKKK..
.KKKKKKWWKKKKKK.
.KKKKKKWWKKKKKK.
.KKEEKKWWKKEEKK.
.KKEEKWWWWKEEKK.
.KKEEKWWWWKEEKK.
.KKKKKWWWWKKKKK.
.KKKKWWNNWWKKKK.
.KKKKWWWWWWKKKK.
.KKKWWWWWWWWKKK.
..WWWWWWWWWWWW..
................
""".split()
LETTERS = """
...XX.... XXXXXX... .XXXXXX.. XX.....
..XXXX... XXXXXXX.. XXXXXXXX. XX.....
..XXXX... XX...XXX. XX....XX. XX.....
.XX..XX.. XX....XX. XXX...... XX.....
.XX..XX.. XX....XX. .XXXXXX.. XX.....
.XX..XX.. XX....XX. ..XXXXXX. XX.....
XXXXXXXX. XX....XX. .....XXX. XX.....
XXXXXXXX. XX...XXX. XX....XX. XX.....
XX....XX. XXXXXXX.. XXXXXXXX. XXXXXXX
XX....XX. XXXXXX... .XXXXXX.. XXXXXXX
""".strip().splitlines()
WORD = [" ".join(line.split()).replace(" ", ".") for line in LETTERS]

# The small letters of the full name, seven rows each.
FONT = {
    "A": ".XXX. X...X X...X XXXXX X...X X...X X...X",
    "D": "XXXX. X...X X...X X...X X...X X...X XXXX.",
    "S": ".XXXX X.... X.... .XXX. ....X ....X XXXX.",
    "L": "X... X... X... X... X... X... XXXX",
    "a": ".... .... .XX. ...X .XXX X..X .XXX",
    "b": "X... X... XXX. X..X X..X X..X XXX.",
    "c": ".... .... .XXX X... X... X... .XXX",
    "e": ".... .... .XX. X..X XXXX X... .XXX",
    "i": "X . X X X X X",
    "m": "..... ..... XXXX. X.X.X X.X.X X.X.X X.X.X",
    "n": ".... .... XXX. X..X X..X X..X X..X",
    "o": ".... .... .XX. X..X X..X X..X .XX.",
    "s": ".... .... .XXX X... .XX. ...X XXX.",
    "t": ".X. .X. XXX .X. .X. .X. .XX",
    "u": ".... .... X..X X..X X..X X..X .XXX",
    " ": "... ... ... ... ... ... ...",
}


def write(text: str) -> list[str]:
    return [".".join(rows) for rows in zip(*(FONT[letter].split() for letter in text), strict=True)]


NAME = [write("Autonomous"), write("Data Science Lab")]
# The logo is 48 units high. The text is as high as the cat: "ADSL" at 2 units a pixel, the name at 1.
TEXT_X, WORD_Y, NAME_Y = 56, 3, (27, 38)


def path(rows: list[str], wanted: str, dx: int = 0, dy: int = 0, cell: int = 1) -> str:
    """One path of horizontal runs, so that no seams show between pixels."""
    parts = []
    for y, row in enumerate(rows):
        x = 0
        while x < len(row):
            end = x
            while end < len(row) and row[end] == wanted:
                end += 1
            if end > x:
                run = (end - x) * cell
                parts.append(f"M{x * cell + dx} {y * cell + dy}h{run}v{cell}h-{run}z")
            x = max(end, x + 1)
    return "".join(parts)


def mark(cell: int) -> str:
    size = 16 * cell
    paths = [(SKY, f"M0 0h{size}v{size}h-{size}z")]
    paths += [(color, path(CAT, key, cell=cell)) for key, color in COLORS.items()]
    return "".join(f'<path fill="{color}" d="{d}"/>' for color, d in paths)


def svg(name: str, width: int, height: int, body: str, scale: int) -> None:
    text = (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width * scale}" '
        f'height="{height * scale}" shape-rendering="crispEdges" role="img" '
        f'aria-label="ADSL, Autonomous Data Science Lab">{body}</svg>\n'
    )
    for folder in (HERE, STATIC) if name == "mark.svg" else (HERE,):
        (folder / name).write_text(text, encoding="utf-8", newline="\n")


def paint(image: Image.Image, rows: list[str], colors: dict[str, str], x0: int, y0: int, cell: int) -> None:
    for y, row in enumerate(rows):
        for x, key in enumerate(row):
            if key in colors:
                left, top = x0 + x * cell, y0 + y * cell
                image.paste(colors[key], (left, top, left + cell, top + cell))


def icon(cell: int) -> Image.Image:
    image = Image.new("RGB", (16 * cell, 16 * cell), SKY)
    paint(image, CAT, COLORS, 0, 0, cell)
    return image


def main() -> None:
    svg("mark.svg", 16, 16, mark(1), 16)
    text = path(WORD, "X", TEXT_X, WORD_Y, 2)
    text += "".join(path(line, "X", TEXT_X, y) for line, y in zip(NAME, NAME_Y, strict=True))
    width = TEXT_X + max(2 * len(WORD[0]), len(NAME[1]))
    for name, color in (("logo-light.svg", INK), ("logo-dark.svg", WHITE)):
        svg(name, width, 48, mark(3) + f'<path fill="{color}" d="{text}"/>', 4)
    svg("wordmark.svg", len(WORD[0]), 10, f'<path fill="{INK}" d="{path(WORD, "X")}"/>', 8)

    icon(32).save(HERE / "icon-512.png", optimize=True)
    sizes = [icon(cell) for cell in (1, 2, 3)]
    sizes[-1].save(STATIC / "favicon.ico", sizes=[i.size for i in sizes], append_images=sizes[:-1])

    social = Image.new("RGB", (1280, 640), SKY)  # GitHub's social preview
    left, top = (1280 - 8 * width) // 2, (640 - 8 * 48) // 2
    paint(social, CAT, COLORS, left, top, 24)
    paint(social, WORD, {"X": INK}, left + 8 * TEXT_X, top + 8 * WORD_Y, 16)
    for line, y in zip(NAME, NAME_Y, strict=True):
        paint(social, line, {"X": INK}, left + 8 * TEXT_X, top + 8 * y, 8)
    social.save(HERE / "social-preview.png", optimize=True)


if __name__ == "__main__":
    main()

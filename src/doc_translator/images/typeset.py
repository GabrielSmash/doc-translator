"""A translation lettered in its balloon: comic font, capitals, centered,
each line as wide as the balloon is at its height, as large as the
original letters where it fits; emphasized words in bold italic."""

import re
from collections.abc import Callable
from functools import cache
from importlib.resources import files

import cv2
import numpy as np
import pymupdf

from .balloons import Balloon, lettered

FONT_DIR = files("doc_translator.images") / "fonts"
FONT = "ComicNeue-Bold.ttf"
FONT_NAME = "comicneue"
EMPHASIS_FONT = "ComicNeue-BoldItalic.ttf"
EMPHASIS_FONT_NAME = "comicneuebi"
# Comic Neue Bold Italic is as heavy as Bold; emphasis is heavier in comics
# (a stroke 1.5 times the plain one): outlined in its color this much, in
# font sizes, its stroke goes from 0.10 to 0.15 of the size.
EMPHASIS_OUTLINE = 0.05
# Font size for an OCR line box this tall, when the capitals could not be
# measured: the box holds the capitals and some room (they are 61% of it in
# the comic).
SIZE_PER_LINE = 0.9
LEADING = 1.12
# Kept from the outline, in font sizes.
MARGIN = 0.45
# Sizes tried, as shares of the original's, largest first.
STEPS = [1 - 0.05 * i for i in range(11)]
# The costs of a layout (_arrange): a step of size smaller; a word broken
# at a line's end and a short word ending a line (each, in a line's cost);
# the block's middle a line from the room's.
STEP = 0.05
SIZE_COST = 0.2
HYPHEN_COST = 1.0
LOOSE_COST = 0.5
CENTER_COST = 0.02
# A last line short of its run costs this share of another's: a text ends
# where it ends.
LAST_LINE = 0.3
# A word this short (in letters) goes with the next one.
SHORT_WORD = 2
# Below this share of the original size, the text is reported.
MIN_SCALE = 0.6
# How far the capitals of Comic Neue reach above the baseline, in sizes
# (measured on its "H").
CAP = 0.68


@cache
def _font(name: str = FONT) -> pymupdf.Font:
    return pymupdf.Font(fontfile=str(FONT_DIR / name))


def write(
    page: pymupdf.Page,
    balloon: Balloon,
    text: str,
    scale: float,
    emphasized: list[tuple[int, int]] = (),
    hyphenate: Callable[[str], list[int]] | None = None,
    largest: float = 1.0,
    draw: bool = True,
) -> float:
    """Letter `text` (in capitals where the balloon is) in `balloon` on `page` (`prepare`d); `scale`: page
    units per image pixel; `emphasized`: spans of `text` lettered in bold
    italic; `hyphenate`: where a word may be broken (`hyphenator`). Returns
    the size used, as a share of the original's (below MIN_SCALE when even
    the smallest did not fit). The original is the size whose capitals are
    as tall as the balloon's, in their color. `largest`: the largest size
    taken, as such a share; `draw`: False only measures the size."""
    spans = [(m.start(), m.end()) for m in re.finditer(r"\S+", text)]
    if not spans:
        return 1.0
    # Print keeps its case (a recap page's prose); lettering is in capitals.
    capitals = lettered(" ".join(line.text for line in balloon.lines))
    words = [text[start:end].upper() if capitals else text[start:end] for start, end in spans]
    heavy = [any(start < e and s < end for s, e in emphasized) for start, end in spans]
    fonts = [_font(EMPHASIS_FONT) if h else _font() for h in heavy]
    room = _room(balloon)
    tx0, ty0, tx1, ty1 = balloon.text_box
    pivot = ((tx0 + tx1) / 2, (ty0 + ty1) / 2)
    # A slanted text (an arrow's, page 2): its room turned level around the
    # text's middle, fitted as any, and written turned back.
    # Where the original lines were: each new line goes to the part of the
    # room the original text was in at its height.
    guide = np.zeros(room.shape, np.uint8)
    for line in balloon.lines:
        lx0, ly0, lx1, ly1 = (max(0, v) for v in line.box)
        guide[ly0:ly1, lx0:lx1] = 1
    if angle := balloon.angle:
        turn = cv2.getRotationMatrix2D(pivot, angle, 1.0)
        room = cv2.warpAffine(room.astype(np.uint8), turn, (room.shape[1], room.shape[0]), flags=cv2.INTER_NEAREST) > 0
        guide = cv2.warpAffine(guide, turn, (guide.shape[1], guide.shape[0]), flags=cv2.INTER_NEAREST)
    guide = guide > 0
    base = balloon.cap_height / CAP if balloon.cap_height else balloon.line_height * SIZE_PER_LINE
    if balloon.textured:
        # Print in both cases: its measured "capitals" are its small letters,
        # most of them (its paragraphs were set at 0.6 of its size). Its
        # lines' boxes hold its capitals and descenders.
        base = (balloon.print_height or balloon.line_height) * PRINT_SIZE_PER_LINE
    if balloon.textured and not balloon.left:
        return _write_print(page, balloon, words, heavy, fonts, base, scale, largest, draw)
    blue, green, red = balloon.ink
    # Where the original text was; failing that, the middle of the room: a
    # caption's text can sit near its top, closer than the margin allows
    # ("MINUTES LATER...", page 6).
    ys, xs = np.nonzero(room)
    centers = [pivot, (pivot[0], (ys.min() + ys.max()) / 2)]

    # Words, or the pieces of words a comic breaks at a line's end
    # ("SPIDER-" / "MAN", "DIS-" / "COVERS"): the translation's long words
    # ("INTERROMPESSE?") made it small in a narrow balloon, room left below.
    pieces = [piece for index, word in enumerate(words) for piece in (_pieces(word, index, hyphenate) if hyphenate else [(word, index, False)])]
    joined = [piece[2] for piece in pieces]
    dash = [i + 1 < len(pieces) and joined[i + 1] and not pieces[i][0].endswith("-") for i in range(len(pieces))]
    # A short word ("O", "DE", "A") ends no line: it goes with the next.
    loose = [
        not dash[i] and not (i + 1 < len(pieces) and joined[i + 1]) and len(re.sub(r"[^\w]", "", words[pieces[i][1]])) <= SHORT_WORD
        and not re.search(r"[^\w\s]$", words[pieces[i][1]])
        for i in range(len(pieces))
    ]

    def widths(size: float) -> list[float]:
        return [
            fonts[index].text_length(piece, fontsize=size) + (EMPHASIS_OUTLINE * size if heavy[index] else 0)
            for piece, index, _ in pieces
        ]

    # The size and the lines read best in the balloon's shape: each step
    # smaller costs, as do lines short of their room, broken words and short
    # words at a line's end. Filled from the top, the lines kept the
    # original text's place and were left ragged.
    best = None
    for step in (step for step in STEPS if step <= largest + 1e-9):
        found = _arrange(widths(base * step), joined, dash, loose, room, base * step, guide, pivot[0])
        if found and (best is None or found[0] + SIZE_COST * (1 - step) / STEP < best[0]):
            best = (found[0] + SIZE_COST * (1 - step) / STEP, step, found[1])
    if best:
        _, step, lines = best
    else:
        step = STEPS[-1] * 0.8
        lines = _fit(widths(base * step), room, base * step, centers[0], force=True, guide=guide, joined=joined, dash=dash)
    if not draw:
        return step
    sizes = widths(base * step)
    size = base * step
    space = _font().text_length(" ", fontsize=size)
    color = (red / 255, green / 255, blue / 255)
    # PyMuPDF turns text counterclockwise for a positive angle.
    morph = (pymupdf.Point(pivot[0] * scale, pivot[1] * scale), pymupdf.Matrix(-angle)) if angle else None
    for first, last, x, baseline in lines:
        if balloon.left:
            x = tx0
        for index in range(first, last):
            piece, word, _ = pieces[index]
            page.insert_text(
                (x * scale, baseline * scale),
                piece + ("-" if index == last - 1 and dash[index] else ""),
                fontname=EMPHASIS_FONT_NAME if heavy[word] else FONT_NAME,
                fontsize=size * scale,
                color=color,
                fill=color,
                render_mode=2 if heavy[word] else 0,
                border_width=EMPHASIS_OUTLINE if heavy[word] else 0,
                morph=morph,
            )
            x += sizes[index] + (0 if index + 1 < len(pieces) and pieces[index + 1][2] else space)
    return step


# Font size for a line of print this tall (its box, from capitals to
# descenders).
PRINT_SIZE_PER_LINE = 0.85
# Print's lines are justified; a gap between words this many spaces wide at
# most, or the line is set from the left.
MAX_GAP = 4.0


def _write_print(page, balloon: Balloon, words, heavy, fonts, base: float, scale: float, largest: float, draw: bool):
    """A paragraph of print set as print is: in its box's width from its top,
    its lines justified and its last centered, at the original's line pitch;
    the largest size whose lines fit in its box's height. Set as a balloon's
    (centered, shaped, in the original lines' height) a recap's paragraphs
    were small in the middle of their box (Iron Man page 2)."""
    x0, y0, x1, y1 = balloon.box
    width, height = x1 - x0, y1 - y0
    best = None
    for step in (step for step in STEPS if step <= largest + 1e-9):
        size = base * step
        pitch = max(balloon.pitch * step, size * LEADING)
        widths = [font.text_length(word, fontsize=size) for font, word in zip(fonts, words)]
        lines = _wrapped(widths, font_space := fonts[0].text_length(" ", fontsize=size), width)
        best = (step, size, pitch, widths, font_space, lines)
        if len(lines) * pitch <= height + (pitch - size * CAP):
            break
    if best is None:
        return largest
    step, size, pitch, widths, space, lines = best
    if not draw:
        return step
    blue, green, red = balloon.ink
    color = (red / 255, green / 255, blue / 255)
    for row, (first, last) in enumerate(lines):
        used = sum(widths[first:last])
        count = last - first
        baseline = y0 + size * CAP + row * pitch
        gap = space
        if row + 1 < len(lines) and count > 1 and (width - used) / (count - 1) <= MAX_GAP * space:
            gap = (width - used) / (count - 1)
            x = x0
        elif row + 1 < len(lines):
            x = x0
        else:
            x = x0 + (width - used - space * (count - 1)) / 2
        for index in range(first, last):
            page.insert_text(
                (x * scale, baseline * scale),
                words[index],
                fontname=EMPHASIS_FONT_NAME if heavy[index] else FONT_NAME,
                fontsize=size * scale,
                color=color,
                fill=color,
                render_mode=2 if heavy[index] else 0,
                border_width=EMPHASIS_OUTLINE if heavy[index] else 0,
            )
            x += widths[index] + gap
    return step


def _wrapped(widths: list[float], space: float, width: float) -> list[tuple[int, int]]:
    """Words of `widths` in lines of `width`, each as full as it can be."""
    lines, first, used = [], 0, 0.0
    for index, word in enumerate(widths):
        if index > first and used + space + word > width:
            lines.append((first, index))
            first, used = index, word
        else:
            used += (space if index > first else 0) + word
    if widths:
        lines.append((first, len(widths)))
    return lines


def hyphenator(language: str) -> Callable[[str], list[int]] | None:
    """Where a word of `language` ("pt_BR") may be broken, as a comic does
    ("INTER-ROM-PESSE"); None without the dictionaries (pyphen)."""
    try:
        import pyphen
    except ImportError:
        return None
    if not language or language not in pyphen.LANGUAGES:
        return None
    # Three letters at least on each side: no "IN-" alone at a line's end,
    # no "-VA" alone at the next one's start.
    dictionary = pyphen.Pyphen(lang=language, left=3, right=3)
    return lambda word: dictionary.positions(word.lower())


def _pieces(word: str, index: int, hyphenate: Callable[[str], list[int]]) -> list[tuple[str, int, bool]]:
    """`word` cut where it may be broken: after its own hyphens
    ("HOMEM-" / "ARANHA"), or else between syllables; each piece (text, the
    word's index, whether it continues the piece before)."""
    parts = list(re.finditer(r"[^\W\d_]+", word))
    cuts = {part.end() + 1 for part in parts if part.end() < len(word) and word[part.end()] == "-"}
    if not cuts:
        cuts = {part.start() + p for part in parts for p in hyphenate(part.group())}
    cuts = sorted(c for c in cuts if 0 < c < len(word))
    bounds = [0, *cuts, len(word)]
    return [(word[a:b], index, i > 0) for i, (a, b) in enumerate(zip(bounds, bounds[1:]))]


def prepare(page: pymupdf.Page) -> None:
    """Put the lettering fonts in `page`, once, before `write`."""
    page.insert_font(fontname=FONT_NAME, fontbuffer=_font().buffer)
    page.insert_font(fontname=EMPHASIS_FONT_NAME, fontbuffer=_font(EMPHASIS_FONT).buffer)


def _room(balloon: Balloon) -> np.ndarray:
    """Where letters may go, as a mask in image pixels: the balloon's
    inside, or the text's box for an open balloon."""
    if balloon.mask is not None:
        return balloon.mask > 0
    if balloon.room_mask is not None:
        return balloon.room_mask > 0
    x0, y0, x1, y1 = (int(v) for v in balloon.room())
    width, height = max(x1 + 2, 1), max(y1 + 2, 1)
    mask = np.zeros((height, width), bool)
    mask[max(0, y0) : y1, max(0, x0) : x1] = True
    return mask


def _fit(
    widths: list[float],
    room: np.ndarray,
    size: float,
    center: tuple[float, float],
    force: bool = False,
    guide: np.ndarray | None = None,
    joined: list[bool] | None = None,
    dash: list[bool] | None = None,
) -> list[tuple[int, int, float, float]] | None:
    """Lines (first word, end word, left x, baseline) of words this wide at
    `size`, centered on `center`, each within the room at its height; None
    if they do not fit. `joined`: a piece of the word before (no space
    between); `dash`: a piece that takes a hyphen when it ends a line."""
    joined = joined or [False] * len(widths)
    dash = dash or [False] * len(widths)
    margin = max(1, int(MARGIN * size))
    inside = cv2.erode(room.astype(np.uint8), np.ones((2 * margin + 1, 2 * margin + 1), np.uint8)) > 0
    space = _font().text_length(" ", fontsize=size)
    hyphen = _font().text_length("-", fontsize=size)
    line_height = size * LEADING
    cx, cy = center
    for count in range(1, len(widths) + 1):
        top = cy - count * line_height / 2
        spans = [_span(inside, top + i * line_height, top + (i + 1) * line_height, cx, guide) for i in range(count)]
        if not force and any(span is None for span in spans):
            if top < 0 or all(span is None for span in spans):
                return None
            continue
        lines, index = [], 0
        for i, span in enumerate(spans):
            left, right = span if span else (cx - size * 4, cx + size * 4)
            first, width = index, 0.0
            limit = right - left
            while index < len(widths):
                # A word whole, or as many of its pieces as fit, with a
                # hyphen ("ESPE-" / "RAVA"), as a comic's lines are filled.
                end = index + 1
                while end < len(widths) and joined[end]:
                    end += 1
                gap = space if index > first else 0
                whole = sum(widths[index:end]) + gap
                if width + whole <= limit:
                    width += whole
                    index = end
                    continue
                start = index
                while index < end and width + gap + widths[index] + (hyphen if dash[index] else 0) <= limit:
                    width += widths[index] + gap
                    gap = 0
                    index += 1
                if index == start and start > first:
                    break
                if index == first and force:
                    width, index = widths[index], index + 1
                break
            if index == first:
                break
            width += hyphen if dash[index - 1] else 0
            mid = (left + right) / 2
            baseline = top + i * line_height + (line_height + CAP * size) / 2
            lines.append((first, index, mid - width / 2, baseline))
        if index == len(widths) and len(lines) == count:
            return lines
        if force and count == len(widths):
            return lines
    return None


def _arrange(
    widths: list[float],
    joined: list[bool],
    dash: list[bool],
    loose: list[bool],
    room: np.ndarray,
    size: float,
    guide: np.ndarray,
    cx: float,
) -> tuple[float, list[tuple[int, int, float, float]]] | None:
    """The best lines (first piece, end piece, left x, baseline) of pieces
    this wide at `size` in the room, with their cost; None if none fit.
    Every block of lines, at every height in the room a half line apart, is
    tried; in each, the pieces are split into lines (consecutive, each within
    its line's run) at the least cost: a line short of its run costs the
    square of the share left, so the lines follow the balloon's outline,
    short at its top and bottom, long at its middle. A word broken and a
    short word ending a line cost more; a block off the room's middle too."""
    margin = max(1, int(MARGIN * size))
    inside = cv2.erode(room.astype(np.uint8), np.ones((2 * margin + 1, 2 * margin + 1), np.uint8)) > 0
    rows = np.flatnonzero(inside.any(axis=1))
    if not len(rows):
        return None
    space = _font().text_length(" ", fontsize=size)
    hyphen = _font().text_length("-", fontsize=size)
    line_height = size * LEADING
    column = np.flatnonzero(inside[:, int(min(max(cx, 0), inside.shape[1] - 1))])
    middle = (column.min() + column.max()) / 2 if len(column) else (rows.min() + rows.max()) / 2
    # A half line apart from the room's middle: a block of any number of
    # lines centered there is one of them (from the top, a caption one line
    # tall had none: "MINUTOS DEPOIS." was lettered small).
    anchor = middle - line_height / 2
    tops = anchor + line_height / 2 * np.arange(np.ceil((rows.min() - anchor) / (line_height / 2)), np.floor((rows.max() - line_height + 1 - anchor) / (line_height / 2)) + 1)
    runs = [_span(inside, top, top + line_height, cx, guide) for top in tops]
    count = len(widths)
    best = None
    for start in range(len(tops)):
        # layer: end piece -> (cost so far, the lines so far)
        layer: dict[int, tuple[float, list]] = {0: (0.0, [])}
        number = 0
        while layer and start + 2 * number < len(tops) and (run := runs[start + 2 * number]):
            left, right = run
            limit = right - left
            top = tops[start + 2 * number]
            baseline = top + (line_height + CAP * size) / 2
            following: dict[int, tuple[float, list]] = {}
            for first, (cost, lines) in layer.items():
                width = -space
                for end in range(first + 1, count + 1):
                    width += widths[end - 1] + (0 if joined[end - 1] and end - 1 > first else space)
                    used = width + (hyphen if dash[end - 1] else 0)
                    if used > limit:
                        break
                    penalty = (1 - used / limit) ** 2 * (LAST_LINE if end == count else 1)
                    if end < count and joined[end]:
                        # Twice where the word's end is all the next line holds
                        # ("DER-" / "ROTADO!", the text's last line).
                        penalty += HYPHEN_COST * (2 if all(joined[end:]) else 1)
                    if end < count and loose[end - 1]:
                        penalty += LOOSE_COST
                    total = cost + penalty
                    if end not in following or total < following[end][0]:
                        following[end] = (total, lines + [(first, end, (left + right) / 2 - used / 2, baseline)])
            number += 1
            if count in following:
                total, lines = following[count]
                block = top + line_height - (tops[start])
                score = total / number + CENTER_COST * abs(tops[start] + block / 2 - middle) / line_height
                if best is None or score < best[0]:
                    best = (score, lines)
            layer = {end: value for end, value in following.items() if end < count}
    return best


def _span(
    inside: np.ndarray, top: float, bottom: float, cx: float, guide: np.ndarray | None = None
) -> tuple[float, float] | None:
    """The room's run free from `top` to `bottom`: the one where the original
    text was at that height (`guide`: its lines' boxes), or around `cx`.
    In two balloons joined (page 14), the original text goes from one to the
    other; centered on the whole, lines fell on the narrow join."""
    height, width = inside.shape
    y0, y1 = int(max(0, top)), int(min(height, bottom + 1))
    if y0 >= y1 or top < 0 or bottom >= height:
        return None
    free = inside[y0:y1].all(axis=0)
    if not free.any():
        return None
    edges = np.flatnonzero(np.diff(np.concatenate(([0], free.astype(np.int8), [0]))))
    runs = list(zip(edges[::2], edges[1::2] - 1))
    if guide is not None:
        text = guide[y0:y1].any(axis=0)
        overlap = [int(text[left : right + 1].sum()) for left, right in runs]
        if max(overlap) > 0:
            left, right = runs[int(np.argmax(overlap))]
            return (float(left), float(right))
    x = int(min(max(cx, 0), width - 1))
    for left, right in runs:
        if left <= x <= right:
            return (float(left), float(right))
    left, right = min(runs, key=lambda run: min(abs(run[0] - cx), abs(run[1] - cx)))
    return (float(left), float(right))

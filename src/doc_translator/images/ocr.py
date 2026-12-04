"""The lines of text of a page image, with their boxes (RapidOCR)."""

import math
from dataclasses import dataclass
from functools import cache

import cv2
import numpy as np


@dataclass
class TextLine:
    box: tuple[int, int, int, int]  # x0, y0, x1, y1 in image pixels
    text: str
    score: float  # the OCR's confidence, 0 to 1
    # Degrees, positive descending to the right (the arrows of page 2 of the
    # comic, -13 and 8); its box is then taller than its letters.
    angle: float = 0.0
    height: float = 0.0  # across the line, when slanted; 0: the box's height
    # The OCR's quadrilateral around a slanted line (its box also holds
    # the corners of the lines above and below).
    quad: tuple[tuple[int, int], ...] | None = None

    @property
    def letter_height(self) -> float:
        return self.height or float(self.box[3] - self.box[1])


@cache
def _engine():
    from rapidocr_onnxruntime import RapidOCR

    # Every line comes back, however unsure: one read below the engine's
    # own cut (0.5) is read again here ("US INTO ONE" read "OE", 0.48,
    # Iron Man page 4), and dropped only if still unsure (MIN_SCORE).
    return RapidOCR(
        text_score=0.0, intra_op_num_threads=OCR_THREADS, inter_op_num_threads=1
    )


# Threads the OCR runs on. Left to itself it takes every core and the
# desktop stalls; 4 read four Iron Man pages in 20.3 s against 19.7 s on
# all 12 (2: 25.5 s), at 4 cores busy instead of 6.
OCR_THREADS = 4


# A line slanted this many degrees or more is lettered slanted; lettering
# stands within 1 degree.
SLANTED = 3

# A line read with less confidence is read again from its box with some
# room around it (the page's boxes are tight): "1.NOO10O" (0.59) is then
# "OUT!DON'T" (0.96). The new reading is kept when it is surer and sure.
RETRY_SCORE = 0.85
RETRY_ROOM = 1 / 3  # of the line's height, on each side


# A line read less surely than this, even read again, is not text (the
# engine's own cut).
MIN_SCORE = 0.5

# Letters this tall or shorter, in pixels, are small for the OCR's detector:
# it leaves out whole lines of them (Iron Man's, 17 pixels: "UNDERSTUDIES?",
# "THE BUILDING!"), and finds them in the page enlarged this many times.
# Spider-Man's, 37 pixels, are read whole as they are.
SMALL_LETTERS = 24
ENLARGED = 2
# A line of the enlarged page is one of the page's when this share of the
# smaller of their boxes is in both.
SAME_BOX = 0.3


def read(image: np.ndarray) -> list[TextLine]:
    """Lines of `image` (BGR), as the OCR finds them."""
    lines = _lines(image)
    small = bool(lines) and float(np.median([line.letter_height for line in lines])) <= SMALL_LETTERS
    if small:
        lines = _merged(lines, _lines(image, ENLARGED))
    # Light letters on a dark box are read in pieces ("ndustrialistTonyStark
    # was", Iron Man page 2) and whole in the page's negative.
    # In gray: the negative of a blue box's colors is orange, its letters
    # less apart from it.
    negative = cv2.cvtColor(255 - cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
    lines = _negative_merged(image, lines, _lines(negative))
    lines = [_again(image, line, small) if line.score < RETRY_SCORE else line for line in lines]
    lines = [line for line in lines if line.score >= MIN_SCORE and line.text.strip()]
    return [_widened(image, line, lines) for line in lines]


def _lines(image: np.ndarray, scale: float = 1) -> list[TextLine]:
    """The engine's lines of `image` read `scale` times larger, their boxes
    in `image`'s pixels."""
    if scale != 1:
        image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    # No line of a page is upside down: the engine's turn finder turned some
    # ("YOU HOLD DOWN" read "NMOA4OHNOK", Iron Man page 4).
    result, _ = _engine()(image, use_cls=False)
    lines = []
    for box, text, score in result or []:
        box = [(x / scale, y / scale) for x, y in box]
        xs = [point[0] for point in box]
        ys = [point[1] for point in box]
        line = TextLine((int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys))), text, float(score))
        (left_x, left_y), (right_x, right_y) = box[0], box[1]
        angle = math.degrees(math.atan2(right_y - left_y, right_x - left_x))
        if abs(angle) >= SLANTED:
            line.angle = angle
            line.height = (math.dist(box[0], box[3]) + math.dist(box[1], box[2])) / 2
            line.quad = tuple((int(x), int(y)) for x, y in box)
        lines.append(line)
    return lines


def _merged(lines: list[TextLine], other: list[TextLine]) -> list[TextLine]:
    """`lines`, with the lines of another reading of the page (enlarged, its
    negative) they leave out; one read more surely takes the place of the
    page's, one read whole the place of its pieces."""
    lines = list(lines)
    for line in other:
        over = [i for i, old in enumerate(lines) if _shared(line.box, old.box) > SAME_BOX]
        if not over:
            lines.append(line)
        elif len(over) == 1 and line.score > lines[over[0]].score and len(line.text) >= len(lines[over[0]].text):
            lines[over[0]] = line
    return lines


def _negative_merged(image: np.ndarray, lines: list[TextLine], negative: list[TextLine]) -> list[TextLine]:
    """`lines`, with the lines of the page's negative of light letters: one
    takes the place of the pieces the page's reading made of it, read whole
    there. Its other lines are left out: dark letters are read in the page
    itself, and the negative reads the art's marks ("Mm", "云", Spider-Man's
    pages 7 and 15)."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    for line in negative:
        over = [i for i, old in enumerate(lines) if _shared(line.box, old.box) > SAME_BOX]
        # Its pieces can overlap each other (read by the enlarged page too):
        # it is to hold as much as the longest.
        letters = max((_letter_count(lines[i].text) for i in over), default=0)
        if line.score >= RETRY_SCORE and _light_letters(gray, line.box) and _letter_count(line.text) >= letters:
            lines = [old for i, old in enumerate(lines) if i not in over] + [line]
    return lines


# Letters lighter than their ground: the brightest pixels of the line's box
# are farther from its middle tone than the darkest (letters are the fewer).
LIGHT_SHARE = 10  # percentiles at each end


def _light_letters(gray: np.ndarray, box: tuple[int, int, int, int]) -> bool:
    x0, y0, x1, y1 = box
    crop = gray[max(0, y0) : y1, max(0, x0) : x1]
    if not crop.size:
        return False
    low, middle, high = np.percentile(crop, (LIGHT_SHARE, 50, 100 - LIGHT_SHARE))
    return high - middle > middle - low


def _letter_count(text: str) -> int:
    return sum(c.isascii() and c.isalnum() for c in text)


def _shared(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    """The share of the smaller of boxes `a` and `b` that is in both."""
    width = min(a[2], b[2]) - max(a[0], b[0])
    height = min(a[3], b[3]) - max(a[1], b[1])
    smaller = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
    return max(0, width) * max(0, height) / max(1, smaller)


def read_crop(image: np.ndarray) -> list[TextLine]:
    """Lines of a small image (a part of a page read again), as read: no
    second reading of unsure lines."""
    result, _ = _engine()(image)
    lines = []
    for box, text, score in result or []:
        xs = [point[0] for point in box]
        ys = [point[1] for point in box]
        lines.append(TextLine((int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys))), text, float(score)))
    return lines


def read_line(crop: np.ndarray) -> tuple[str, float] | None:
    """The text of a crop holding one line, and the OCR's confidence."""
    result, _ = _engine()(crop, use_det=False, use_cls=False)
    return (result[0][0], float(result[0][1])) if result and result[0][0].strip() else None


def _again(image: np.ndarray, line: TextLine, small: bool = False) -> TextLine:
    """`line` read again alone: with room around its box, and in its box
    alone (with room, a line of small letters takes in some of the next:
    "LITTLE HELP?" 0.83 with room, 0.94 without), enlarged too if `small`.
    The surest reading is kept."""
    x0, y0, x1, y1 = line.box
    room = int((y1 - y0) * RETRY_ROOM)
    crops = [image[max(0, y0 - room) : y1 + room, max(0, x0 - room) : x1 + room]]
    if line.score < MIN_SCORE:
        crops.append(image[max(0, y0) : y1, max(0, x0) : x1])
    if small:
        crops += [cv2.resize(crop, None, fx=ENLARGED, fy=ENLARGED, interpolation=cv2.INTER_CUBIC) for crop in crops]
    best = line
    for crop in crops:
        if not crop.size:
            continue
        result, _ = _engine()(crop, use_det=False, use_cls=False)
        if result:
            text, score = result[0][0], float(result[0][1])
            # A reading that only drops characters tells nothing new and loses
            # what it drops ("12t", the cover's "12¢", read again "12").
            if score > best.score and score >= RETRY_SCORE and text.strip() and not _drops(line.text, text):
                best = TextLine(line.box, text, score, line.angle, line.height, line.quad)
    return best


# Ink darker than this is lettering, for a line's ends.
INK_GRAY = 110
# A letter next to a line's end: this tall and wide, in the line's heights,
# at most this far from it.
END_LETTER = (0.5, 1.6)
END_WIDTH = 1.5
END_GAP = 0.5
# Read again with it, the line's ends are found by this many of their
# characters; at most this many letters are added at an end; the new
# reading is this sure at least.
END_ANCHOR = 3
END_LETTERS = 2
END_SCORE = 0.7


def _widened(image: np.ndarray, line: TextLine, lines: list[TextLine]) -> TextLine:
    """`line`, read again with the letter beside one of its ends its box
    left out: a caption's first letter lettered larger ("LATER" read
    "ATER", page 14). Taken when the new reading holds the old one and more,
    and is sure."""
    if line.angle:
        return line
    x0, y0, x1, y1 = line.box
    tall = y1 - y0
    height, width = image.shape[:2]
    cx0, cy0 = max(0, x0 - 2 * tall), max(0, y0 - tall // 2)
    cx1, cy1 = min(width, x1 + 2 * tall), min(height, y1 + tall // 2)
    gray = cv2.cvtColor(image[cy0:cy1, cx0:cx1], cv2.COLOR_BGR2GRAY)
    count, _, stats, _ = cv2.connectedComponentsWithStats((gray < INK_GRAY).astype(np.uint8), connectivity=8)
    others = [other.box for other in lines if other is not line]
    left, right = x0, x1
    for sx, sy, sw, sh, _ in stats[1:count]:
        sx0, sy0, sx1, sy1 = cx0 + sx, cy0 + sy, cx0 + sx + sw, cy0 + sy + sh
        touches_crop = sx == 0 or sy == 0 or sx + sw == cx1 - cx0 or sy + sh == cy1 - cy0
        sized = END_LETTER[0] * tall <= sh <= END_LETTER[1] * tall and sw <= END_WIDTH * tall
        on_row = min(sy1, y1) - max(sy0, y0) >= sh / 2
        held = any(min(sx1, ox1) > max(sx0, ox0) and min(sy1, oy1) > max(sy0, oy0) for ox0, oy0, ox1, oy1 in others)
        if touches_crop or not sized or not on_row or held:
            continue
        if sx1 <= x0 + tall / 4 and x0 - sx1 <= END_GAP * tall:
            left = min(left, sx0)
        elif sx0 >= x1 - tall / 4 and sx0 - x1 <= END_GAP * tall:
            right = max(right, sx1)
    if (left, right) == (x0, x1):
        return line
    room = int(tall * RETRY_ROOM)
    read = read_line(image[max(0, y0 - room) : y1 + room, max(0, left - room) : right + room])
    if read is None or read[1] < END_SCORE:
        return line
    # Read wider, the line is read less surely ("SChOOL"): only the letters
    # added at its ends are taken, and the line kept as read.
    text, new = line.text, read[0].upper()
    head, tail = text[:END_ANCHOR].upper(), text[-END_ANCHOR:].upper()
    if left < x0:
        start = new.find(head)
        if not 0 < start <= END_LETTERS or not new[:start].isalpha():
            return line
        text = read[0][:start] + text
    if right > x1:
        end = new.rfind(tail) + len(tail)
        if not 0 < len(new) - end <= END_LETTERS or not new[end:].isalpha() or new.rfind(tail) < 0:
            return line
        text += read[0][end:]
    return TextLine((int(left), y0, int(right), y1), text, line.score)


def _drops(old: str, new: str) -> bool:
    """`new` is `old` with characters left out."""
    rest = iter(old)
    return len(new) < len(old) and all(c in rest for c in new)

"""Pages that are images (ADR 0008), on a synthetic comic page: balloons
drawn, lettered in capitals, the whole page made one image."""

import re

import pymupdf
import pytest

cv2 = pytest.importorskip("cv2")
pytest.importorskip("rapidocr_onnxruntime")

import numpy as np

from doc_translator.images import balloons, clean, image_pages, ocr
from doc_translator.images.text import join, respace
from doc_translator.images.typeset import FONT, FONT_DIR
from doc_translator.terms import repeated_phrases
from doc_translator.translators.base import UnitTranslation

WIDTH, HEIGHT = 1200, 900
LETTERING = f"@font-face {{font-family: comic; src: url({FONT});}} p {{font-family: comic; text-align: center; font-size: 30px; margin: 0;}}"


def comic_page(caption_ink: str = "#000") -> bytes:
    """Two panels; a round balloon in the first, a caption box and a
    balloon in the second. Drawn as vectors, then flattened to an image."""
    drawn = pymupdf.open()
    page = drawn.new_page(width=WIDTH, height=HEIGHT)
    archive = pymupdf.Archive(str(FONT_DIR))
    for panel in (pymupdf.Rect(40, 40, 580, 860), pymupdf.Rect(620, 40, 1160, 860)):
        page.draw_rect(panel, color=(0, 0, 0), fill=(0.55, 0.75, 0.9), width=6)
    page.draw_oval(pymupdf.Rect(90, 100, 530, 360), color=(0, 0, 0), fill=(1, 1, 1), width=5)
    page.insert_htmlbox(pymupdf.Rect(160, 160, 460, 320), "<p>THE MACHINE IS READY! NOW WE WAIT.</p>", css=LETTERING, archive=archive)
    page.draw_rect(pymupdf.Rect(640, 60, 1140, 170), color=(0, 0, 0), fill=(1, 1, 0.6), width=4)
    page.insert_htmlbox(pymupdf.Rect(660, 75, 1120, 165), f'<p style="color: {caption_ink}">LATER, IN THE LAB...</p>', css=LETTERING, archive=archive)
    page.draw_oval(pymupdf.Rect(680, 420, 1100, 680), color=(0, 0, 0), fill=(1, 1, 1), width=5)
    page.insert_htmlbox(pymupdf.Rect(750, 480, 1030, 640), "<p>WHERE IS THE KEY?</p>", css=LETTERING, archive=archive)
    picture = page.get_pixmap(dpi=72)
    doc = pymupdf.open()
    flat = doc.new_page(width=WIDTH, height=HEIGHT)
    flat.insert_image(flat.rect, stream=picture.tobytes("jpeg"))
    return doc.tobytes()


@pytest.fixture(scope="module")
def page_image():
    doc = pymupdf.open("pdf", comic_page())
    data = doc.extract_image(doc[0].get_image_info(xrefs=True)[0]["xref"])["image"]
    return cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)


def test_a_page_that_is_one_image_is_an_image_page():
    assert image_pages(pymupdf.open("pdf", comic_page())) == [0]


def test_a_pdf_of_page_images_goes_to_the_comic_process():
    from doc_translator.modes import DocumentError, choose

    comic = pymupdf.open("pdf", comic_page())
    assert choose(comic).name == "comic"
    assert choose(comic).engine == "llm"
    with pytest.raises(DocumentError, match="--mode comic"):
        choose(comic, "document")


def test_balloons_are_found_in_reading_order(page_image):
    found = balloons.find(page_image, ocr.read(page_image))
    texts = [respace(join([line.text for line in b.lines])).upper() for b in found]
    # Panel by panel: the first panel's balloon, then the caption and the
    # balloon of the second.
    assert [t.replace(" ", "") for t in texts] == ["THEMACHINEISREADY!NOWWEWAIT.", "LATER,INTHELAB...", "WHEREISTHEKEY?"]
    assert [b.round for b in found] == [True, False, True]
    assert all(not b.open for b in found)


def test_the_letters_are_erased_and_the_outline_kept(page_image):
    image = page_image.copy()
    found = balloons.find(image, ocr.read(image))
    clean.erase(image, found)
    for balloon in found:
        x0, y0, x1, y1 = balloon.text_box
        inside = cv2.cvtColor(image[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
        assert inside.min() > 150  # no dark letters left
    # The first balloon's outline, left of its text, is still black.
    assert image[222:238, 84:100].min() < 80


def test_marks_the_ocr_left_out_of_a_closed_balloon_are_erased(page_image):
    """The dots of "LATER..." the OCR did not put in the line (page 6)."""
    image = page_image.copy()
    found = balloons.find(image, ocr.read(image))
    first = found[0]
    x0, y0, x1, y1 = first.text_box
    lx0, ly0, _, ly1 = first.lines[0].box
    cv2.circle(image, (lx0 - 20, (ly0 + ly1) // 2), 4, (0, 0, 0), -1)  # beside a line
    # Under the text, a ring as small as a letter is a thought balloon's
    # bubble (page 14), not an "O" left out.
    cv2.circle(image, ((x0 + x1) // 2 + 60, y1 + 22), 8, (0, 0, 0), 2)
    assert first.mask[y1 + 22, (x0 + x1) // 2 + 60]
    # Away from the text, a mark is art the region holds (a door, page 6).
    cv2.circle(image, ((x0 + x1) // 2, y1 + 50), 4, (0, 0, 0), -1)
    assert first.mask[y1 + 50, (x0 + x1) // 2]
    # Near the text, a long shape is art too (an outline, a wall the region
    # reaches, page 6).
    cv2.rectangle(image, (x0, y1 + 10), (x0 + 150, y1 + 16), (0, 0, 0), -1)
    assert first.mask[y1 + 13, x0 + 150]
    clean.erase(image, found)
    assert image[y1 + 13, x0 + 75].max() < 80
    assert cv2.cvtColor(image[(ly0 + ly1) // 2 - 6 : (ly0 + ly1) // 2 + 6, lx0 - 26 : lx0 - 14], cv2.COLOR_BGR2GRAY).min() > 150
    assert image[y1 + 50, (x0 + x1) // 2].max() < 80
    assert image[y1 + 22, (x0 + x1) // 2 + 60 - 8].max() < 80  # the bubble's ring


def open_balloon_page() -> np.ndarray:
    """A balloon whose outline has a gap into its panel (an open one), its
    text close to its outline."""
    drawn = pymupdf.open()
    page = drawn.new_page(width=WIDTH, height=HEIGHT)
    archive = pymupdf.Archive(str(FONT_DIR))
    page.draw_rect(pymupdf.Rect(270, 170, 730, 470), color=(0, 0, 0), fill=(0.55, 0.75, 0.9), width=6)
    page.draw_oval(pymupdf.Rect(300, 200, 700, 400), color=(0, 0, 0), fill=(1, 1, 1), width=5)
    page.draw_rect(pymupdf.Rect(480, 390, 520, 410), color=None, fill=(1, 1, 1))  # the gap
    page.insert_htmlbox(pymupdf.Rect(340, 250, 660, 350), "<p>SIM! ENTRE! FECHE A PORTA!</p>", css=LETTERING, archive=archive)
    picture = page.get_pixmap(dpi=72)
    return cv2.imdecode(np.frombuffer(picture.tobytes("png"), np.uint8), cv2.IMREAD_COLOR)


def test_an_open_balloon_is_erased_within_its_outline():
    """Its lines' boxes, run past its outline, are painted only where the
    balloon is: no squares of its color over the outline and the panel
    (page 6). A letter the OCR left out beside a line goes too ("I" of "I
    NEVER")."""
    from doc_translator.images.ocr import TextLine

    image = open_balloon_page()
    lines = ocr.read(image)
    # A box crossing the outline, as the OCR's do near it.
    x0, y0, x1, y1 = lines[0].box
    lines[0] = TextLine((x0, y0, 700, y1), lines[0].text, lines[0].score)
    [balloon] = balloons.find(image, lines)
    assert balloon.open
    sx0, sy0, sx1, sy1 = lines[1].box  # "PORTA!", away from the outline
    cv2.putText(image, "I", (sx0 - 25, sy1 - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 3)
    # Hair reaching into the last line's box from under it (page 6).
    cv2.rectangle(image, (sx1 - 20, sy1 - 6), (sx1 + 40, sy1 + 60), (40, 40, 40), -1)
    before = image.copy()
    clean.erase(image, [balloon])
    changed = (before != image).any(axis=2)
    assert not (changed & (balloon.room_mask == 0)).any()
    # The panel's light color around the balloon is part of its region, and
    # stays (no corners painted over it).
    panel = (np.abs(before.astype(int) - before[180, 280].astype(int)).sum(axis=2) < 30)
    assert not (changed & panel).any()
    assert (image[sy1 - 6 : sy1 + 60, sx1 - 20 : sx1 + 40] == 40).all()  # the hair is whole
    # The room to letter in is the balloon's, not the panel's through the
    # gap (page 11: the translation ran out of a thought balloon).
    assert not ((balloon.room_mask > 0) & panel).any()
    assert cv2.cvtColor(image[sy0:sy1, sx0 - 30 : sx0 - 2], cv2.COLOR_BGR2GRAY).min() > 150


def test_a_text_that_cannot_be_erased_is_left_as_drawn():
    """Its letters not where they were taken to be ("JULY" on the cover, in
    a white box, taken to be on the sky's blue): erasing would miss most of
    them and the translation would sit over the original. It is left as it
    is, and not lettered again."""
    image = open_balloon_page()
    [balloon] = balloons.find(image, ocr.read(image))
    assert balloon.open
    balloon.color = (230, 190, 140)  # the panel's blue, not the balloon's white
    before = image.copy()
    assert clean.erase(image, [balloon]) == [False]
    assert (image == before).all()


def test_a_translation_goes_in_the_middle_of_its_room_where_the_text_was_too_high():
    """A caption's text near its top ("MINUTES LATER...", page 6): centered
    there, the translation was lettered small; in the middle of the caption
    it fits at the original size."""
    from doc_translator.images import typeset
    from doc_translator.images.ocr import TextLine

    mask = np.zeros((300, 800), np.uint8)
    mask[100:175, 200:580] = 255
    caption = balloons.Balloon(
        [TextLine((230, 113, 540, 144), "MINUTES LATER...", 1.0)], (200, 100, 579, 174), (200, 250, 250),
        mask=mask, round=False, cap_height=21.0,
    )
    page = pymupdf.open().new_page(width=800, height=300)
    typeset.prepare(page)
    assert typeset.write(page, caption, "MINUTOS DEPOIS...", 1.0) == 1.0


def test_digits_read_for_letters_are_letters_again():
    """Hand lettering's I, S and O read as 1, 5 and 0: the translation had to
    keep "I5THAT" (every number of the original stays)."""
    assert respace("OUR AGREEMENT, J.J., I5THATYOU'RE NEVER") == "OUR AGREEMENT, J.J., IS THAT YOU'RE NEVER"
    assert respace("WHAT YOU DON'T 151T?") == "WHAT YOU DON'T IS IT?"
    assert respace("ROOM 1201, IN 1963") == "ROOM 1201, IN 1963"  # numbers stay
    # A J or an "!" read for an I ("SPEAK-ING", page 14; "IT'S", page 6);
    # initials and sentences' ends stay.
    assert respace(join(["HE'S SPEAK-", "JNG TO OUR"])) == "HE'S SPEAKING TO OUR"
    assert respace("SEE?BUT !T'STRUE!I'M") == "SEE?BUT IT'S TRUE!I'M"
    assert respace("JUST A JOKE, J.J.! HEY!WAIT") == "JUST A JOKE, J.J.! HEY!WAIT"
    # A common letter read for another, when that makes much likelier words
    # ("STUOIES", page 14); likely words as they are stay ("DR.", "I OWE").
    assert respace("DOYOURBESTINYOURSTUOIES!") == "DO YOUR BEST IN YOUR STUDIES!"
    assert respace("I GROW BOREOWITH THIS GAME!") == "I GROW BORED WITH THIS GAME!"
    assert respace("THEPIXOFDR.OCTOPUS! ANDIOWEYOU") == "THE PIX OF DR.OCTOPUS! AND I OWE YOU"
    # A U read as an L (Iron Man 019): "MY FALLT" was cut "MY FA I LT", and
    # the balloon translated "QUASE..." by both models.
    assert respace(join(["HARDLY.", "THISISALLMY", "FALLT."])) == "HARDLY. THIS IS ALL MY FAULT."
    assert respace("YOLRBETRAYALSDOSTING") == "YOUR BETRAYALS DO STING"
    # The price: a cents sign the OCR read as a letter (the cover's "12¢").
    assert respace("MARVEL COMICS 12t GROUP") == "MARVEL COMICS 12¢ GROUP"
    # Joined to the next line's word ("12tGROUP"), as lines ending in a
    # letter are.
    assert respace(join(["MARVEL", "COMICS", "12t", "GROUP"])) == "MARVEL COMICS 12¢ GROUP"


def test_a_line_read_unsure_is_read_again_with_room_around_it(monkeypatch):
    from doc_translator.images import ocr as ocr_

    class Engine:
        def __call__(self, image, use_det=None, use_cls=None):
            if use_det is False:  # the line, read again
                return [["OUT!DON'T", 0.96]], None
            return [[[[10, 10], [90, 10], [90, 40], [10, 40]], "1.NOO10O", 0.59]], None

    monkeypatch.setattr(ocr_, "_engine", lambda: Engine())
    assert [line.text for line in ocr_.read(np.full((60, 120, 3), 255, np.uint8))] == ["OUT!DON'T"]

    class Unsure(Engine):
        def __call__(self, image, use_det=None, use_cls=None):
            if use_det is False:
                return [["L!", 0.68]], None  # surer, not sure: the door's "1201"
            return [[[[10, 10], [90, 10], [90, 40], [10, 40]], "1201", 0.51]], None

    monkeypatch.setattr(ocr_, "_engine", lambda: Unsure())
    assert [line.text for line in ocr_.read(np.full((60, 120, 3), 255, np.uint8))] == ["1201"]

    class Shorter(Engine):
        def __call__(self, image, use_det=None, use_cls=None):
            if use_det is False:
                return [["12", 0.97]], None  # sure, but only drops the price's sign
            return [[[[10, 10], [90, 10], [90, 40], [10, 40]], "12t", 0.75]], None

    monkeypatch.setattr(ocr_, "_engine", lambda: Shorter())
    assert [line.text for line in ocr_.read(np.full((60, 120, 3), 255, np.uint8))] == ["12t"]


def test_lines_with_an_outline_between_them_are_two_texts():
    """A thought balloon whose outline has gaps is one region with the
    caption over it (page 6): the outline between their lines parts them."""
    from doc_translator.images.ocr import TextLine

    caption = TextLine((100, 100, 600, 130), "THEN SUDDENLY HIS ARMS MOVE", 1.0)
    thought = TextLine((200, 160, 400, 190), "I'VE GOT TO BREAK", 1.0)
    below = TextLine((200, 190, 400, 220), "THOSE BARS!", 1.0)
    walls = np.zeros((300, 700), bool)
    assert len(balloons._groups([caption, thought, below], walls)) == 1
    walls[145, 150:450] = True  # the thought balloon's outline
    texts = balloons._groups([caption, thought, below], walls)
    assert sorted(len(t) for t in texts) == [1, 2]


def test_lines_of_balloons_side_by_side_are_not_one_text():
    """Two balloons touching ("WHAT IS IT? YOU-- OH, NO! NO!" and "HA-HA! YOU
    DON'T BELIEVE...", page 6): lines on a row close to each other, and
    lines meeting at a corner, with the outline between them."""
    from doc_translator.images.ocr import TextLine

    walls = np.zeros((200, 300), np.uint8)
    walls[:, 100] = 255  # the outline between the balloons
    left, right = TextLine((10, 20, 95, 50), "OH, NO! NO!", 1.0), TextLine((105, 22, 190, 52), "WHAT YOU", 1.0)
    assert not balloons._linked(left, right, walls)
    assert balloons._linked(left, right, np.zeros_like(walls))  # one balloon: one text
    corner = TextLine((94, 48, 200, 80), "SEE? BUT", 1.0)
    assert not balloons._linked(left, corner, np.zeros_like(walls))
    under = TextLine((20, 52, 90, 82), "WHAT", 1.0)
    assert balloons._linked(left, under, np.zeros_like(walls))


def test_lines_not_parallel_are_not_one_text():
    """A sound effect lettered slanted next to a balloon, on the panel the
    balloon's region leaks into ("BR-I-I-NG" under "THERE'S THE PHONE!",
    page 13): a text's lines are parallel."""
    from doc_translator.images.ocr import TextLine

    walls = np.zeros((300, 700), np.uint8)
    line = TextLine((256, 100, 608, 131), "THERE'S THE PHONE!", 1.0)
    effect = TextLine((549, 151, 650, 213), "BR-I-I-NG", 1.0, angle=-17.9, height=34)
    assert not balloons._linked(line, effect, walls)
    assert balloons._linked(line, TextLine((549, 151, 650, 213), "BR-I-I-NG", 1.0, angle=-3.0, height=34), walls)


def test_a_line_across_two_balloons_touching_is_cut_between_them(monkeypatch):
    """Two thought balloons touching, their outlines meeting on one row: the
    OCR reads that row as one line ("AND THE ATOMIC POWER MY STRENGTH! I'LL",
    page 12), which joined the two texts. It is cut between their columns,
    each half read again, and each goes to its own text."""
    from doc_translator.images.ocr import TextLine

    monkeypatch.setattr(ocr, "read_line", lambda crop: ("HALF", 0.95))
    left = [TextLine((100, 30 * i, 300, 30 * i + 28), f"LEFT {i}", 1.0) for i in (0, 1, 3, 4)]
    right = [TextLine((400, 30 * i, 600, 30 * i + 28), f"RIGHT {i}", 1.0) for i in (0, 1, 3, 4)]
    across = TextLine((100, 60, 600, 88), "LEFT 2 RIGHT 2", 1.0)
    image = np.full((200, 700, 3), 255, np.uint8)
    walls = np.zeros((200, 700), np.uint8)
    assert len(balloons._groups([*left, *right, across], walls)) == 1
    texts = balloons._columns(image, [*left, *right, across], walls)
    assert len(texts) == 2
    for text in texts:
        assert len(text) == 5
        assert max(line.box[2] for line in text) <= 350 or min(line.box[0] for line in text) >= 350
    # A line as wide as a balloon's others (its text is one column) stays.
    one = [TextLine((100, 30 * i, 600, 30 * i + 28), f"LINE {i}", 1.0) for i in range(5)]
    assert balloons._columns(image, one, walls) == [one]


def test_a_caption_on_a_panels_frame_is_lettering():
    """A caption on the page's background, right on a panel's frame ("AND,
    NOT FAR AWAY...", page 3): the frame's straight lines are not art."""
    from doc_translator.images.ocr import TextLine

    line = TextLine((100, 100, 400, 138), "AND, NOT FAR AWAY...", 1.0)
    walls = np.zeros((400, 600), np.uint8)
    walls[150:155, 60:560] = 255  # the panel's frame under it
    walls[150:400, 420:425] = 255  # and beside it
    region = walls == 0
    region[100:138, 100:400] = False  # its letters
    assert balloons._flat_around(line, region, [line], walls)
    art = walls.copy()
    art[139:158, 110:260] = 255  # a block of art as near, as long as a frame
    assert not balloons._flat_around(line, art == 0, [line], art)


def test_a_letter_set_apart_at_a_lines_end_is_read(monkeypatch):
    """The OCR's box can leave out a line's first letter when it is lettered
    larger ("LATER" read "ATER", page 14) or apart ("I NEVER", page 6): read
    again with it, the letters it adds are taken; the line as read stays."""
    from doc_translator.images.ocr import TextLine

    image = np.full((120, 700, 3), 255, np.uint8)
    cv2.rectangle(image, (90, 38), (104, 82), (0, 0, 0), -1)  # the "L"
    line = TextLine((110, 40, 600, 80), "ATER,ATTHESCHOOL", 0.97)
    monkeypatch.setattr(ocr, "read_line", lambda crop: ("LATEr,AT THE SChOOL", 0.75))
    widened = ocr._widened(image, line, [line])
    assert widened.text == "LATER,ATTHESCHOOL"
    assert widened.box[0] == 90
    # A frame's line beside it is no letter.
    framed = np.full((120, 700, 3), 255, np.uint8)
    cv2.rectangle(framed, (90, 0), (94, 119), (0, 0, 0), -1)
    assert ocr._widened(framed, line, [line]) is line


def test_the_lines_of_a_row_are_read_left_to_right():
    from doc_translator.images.ocr import TextLine

    # Two words of a row, the second a little higher.
    row = [TextLine((1637, 2698, 1864, 2774), "BEGIN!", 1.0), TextLine((1402, 2706, 1629, 2763), "AND NOW", 1.0)]
    assert [l.text for l in balloons._reading(row)] == ["AND NOW", "BEGIN!"]
    # Lines one under the other overlap a little: still top to bottom.
    stack = [TextLine((1416, 1746, 1655, 1824), "EPIC TALE.", 1.0), TextLine((1458, 1715, 1634, 1783), "IN THIS", 1.0)]
    assert [l.text for l in balloons._reading(stack)] == ["IN THIS", "EPIC TALE."]


def test_spaces_the_ocr_dropped_are_put_back():
    assert respace("THEX-RAYSSHOW AN UNCERTAIN AMOUNT OFBRAIN DAMAGE!") == "THE X-RAYS SHOW AN UNCERTAIN AMOUNT OF BRAIN DAMAGE!"
    assert respace(join(["THE RADIA", "TION HAS CAUSED THEM"])) == "THE RADIATION HAS CAUSED THEM"
    assert respace("NOONECAN HOLD HIM") == "NO ONE CAN HOLD HIM"


def test_the_most_used_words_are_chosen():
    """Long words of the dictionary are not enough: "MYNA ME", "THEW ALL",
    "COMET RUE" are words too. The most used ones are taken."""
    assert respace("YOUCANSAYMYNAME!") == "YOU CAN SAY MY NAME!"
    assert respace("UP THEWALL") == "UP THE WALL"
    assert respace("ABOUT TO COMETRUE") == "ABOUT TO COME TRUE"
    assert respace("SUCHAMANISOTTOOCTAVIUS") == "SUCH A MAN IS OTTO OCTAVIUS"
    # Speech: "me" is not rare in a comic ("TOME").
    assert respace("ITMEANTALOTTOME!") == "IT MEANT A LOT TO ME!"


def test_apostrophes_and_misread_letters():
    assert respace("THEY'RETRYING TO") == "THEY'RE TRYING TO"
    assert respace("I'VEGOTTO TRY IT") == "I'VE GOT TO TRY IT"
    assert respace("DOCTOR OCTOPUS'ARMS") == "DOCTOR OCTOPUS' ARMS"
    assert respace("THIS WIRING'LL SUIT ME") == "THIS WIRING'LL SUIT ME"
    assert respace("ABILITYALONEISN'T ENOUGH") == "ABILITY ALONE ISN'T ENOUGH"
    assert respace("ISUREAIN'T") == "I SURE AIN'T"
    # A lone "L" is a misread "I".
    assert respace("LETME UP! LMUSTRETURN") == "LET ME UP! I MUST RETURN"


def test_names_in_capitals_are_found_by_repetition():
    texts = [
        "DOCTOR OCTOPUS IS STILL BREATHING!",
        "NO ONE CAN HOLD DOCTOR OCTOPUS!",
        "THE BRAIN OF DR. OCTOPUS REACTS.",
        "NO ONE! NO ONE AT ALL!",
    ]
    found = repeated_phrases(texts)
    assert "Doctor Octopus" in found and "Dr. Octopus" in found
    assert "No One" not in found  # common words


def test_a_comic_page_is_translated_in_its_balloons(tmp_path):
    from doc_translator.pipeline import translate_pdf

    class Upper:
        cache_id = "upper"

        def translate_units(self, units):
            self.units = units
            return [UnitTranslation("TRADUZIDO " + str(i), []) for i, _ in enumerate(units)]

    source = tmp_path / "comic.pdf"
    source.write_bytes(comic_page())
    engine = Upper()
    result = translate_pdf(source, tmp_path / "out.pdf", engine)
    assert result.images.balloons == 3
    assert all(unit.kind == "balloon" for unit in engine.units)
    from doc_translator.report import Report

    summary = Report.from_result(result, source, tmp_path / "out.pdf").summary()
    assert summary.startswith("1 comic pages, 3 balloons lettered again")
    out = pymupdf.open(tmp_path / "out.pdf")
    written = out[0].get_text()
    assert "TRADUZIDO 0" in written and "TRADUZIDO 2" in written


def test_the_translation_is_lettered_as_tall_and_in_the_color_of_the_original(tmp_path):
    """Lettered 30 px high in red on the caption, black in the balloons: the
    translation's capitals as tall as the original's, in their color."""
    from doc_translator.pipeline import translate_pdf

    class Short:
        cache_id = "short"

        def translate_units(self, units):
            return [UnitTranslation("OI", []) for _ in units]

    source = tmp_path / "comic.pdf"
    source.write_bytes(comic_page(caption_ink="#c00000"))
    doc = pymupdf.open(source)
    data = doc.extract_image(doc[0].get_image_info(xrefs=True)[0]["xref"])["image"]
    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    found = balloons.find(image, ocr.read(image))
    capitals = 30 * 0.68  # Comic Neue's capitals at 30 px
    assert all(abs(b.cap_height - capitals) <= 2 for b in found)
    caption = next(b for b in found if not b.round)
    blue, green, red = caption.ink
    assert red > 150 and green < 80 and blue < 80

    translate_pdf(source, tmp_path / "out.pdf", Short())
    spans = [
        span
        for block in pymupdf.open(tmp_path / "out.pdf")[0].get_text("dict")["blocks"]
        for line in block.get("lines", [])
        for span in line["spans"]
    ]
    assert len(spans) == 3
    assert all(abs(span["size"] - 30) <= 2 for span in spans)
    colors = sorted(span["color"] for span in spans)
    assert colors[0] < 0x303030 and colors[1] < 0x303030  # the balloons: black
    assert colors[2] >> 16 > 150 and (colors[2] >> 8) & 0xFF < 80  # the caption: red


def emphasis_page() -> bytes:
    """A balloon with one emphasized word, heavier and slanted: "MY *ARMS*
    DID IT!" """
    from doc_translator.images.typeset import EMPHASIS_FONT

    drawn = pymupdf.open()
    page = drawn.new_page(width=WIDTH, height=HEIGHT)
    page.draw_rect(page.rect, color=None, fill=(0.55, 0.75, 0.9))
    page.draw_oval(pymupdf.Rect(40, 60, 660, 340), color=(0, 0, 0), fill=(1, 1, 1), width=5)
    plain, heavy = str(FONT_DIR / FONT), str(FONT_DIR / EMPHASIS_FONT)
    x = 175
    for word, font in (("MY", plain), ("ARMS", heavy), ("DID IT!", plain)):
        bold = font == heavy
        page.insert_text(
            (x, 180), word, fontsize=30, fontfile=font, fontname="h" if bold else "p",
            render_mode=2 if bold else 0, border_width=0.06 if bold else 0,
        )
        x += pymupdf.Font(fontfile=font).text_length(word + " ", fontsize=30) + 4
    page.insert_text((165, 230), "THEY CAN DO IT ALL.", fontsize=30, fontfile=plain, fontname="p")
    picture = page.get_pixmap(dpi=72)
    doc = pymupdf.open()
    doc.new_page(width=WIDTH, height=HEIGHT).insert_image(pymupdf.Rect(0, 0, WIDTH, HEIGHT), stream=picture.tobytes("jpeg"))
    return doc.tobytes()


def test_emphasized_words_are_found_and_lettered_in_bold_italic(tmp_path):
    from doc_translator.images import emphasis
    from doc_translator.pipeline import translate_pdf

    doc = pymupdf.open("pdf", emphasis_page())
    data = doc.extract_image(doc[0].get_image_info(xrefs=True)[0]["xref"])["image"]
    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    [balloon] = balloons.find(image, ocr.read(image))
    words = emphasis.measure(image, balloon)
    text = respace(join([line.text for line in balloon.lines]))
    assert emphasis.phrases(balloon, words, text, emphasis.plain_stroke([words])) == ["ARMS"]

    class Arms:
        cache_id = "arms"

        def translate_units(self, units):
            self.units = units
            return [UnitTranslation("MEUS BRAÇOS FIZERAM ISSO! ELES PODEM TUDO.", ["BRAÇOS"]) for _ in units]

    source = tmp_path / "comic.pdf"
    source.write_bytes(emphasis_page())
    engine = Arms()
    result = translate_pdf(source, tmp_path / "out.pdf", engine)
    assert engine.units[0].segments == ["ARMS"]
    assert result.images.emphasized == 1 and not result.images.emphasis_lost
    fonts = {
        span["text"]: span["font"]
        for block in pymupdf.open(tmp_path / "out.pdf")[0].get_text("dict")["blocks"]
        for line in block.get("lines", [])
        for span in line["spans"]
    }
    assert "Italic" in fonts["BRAÇOS"]
    assert all("Italic" not in font for text, font in fonts.items() if text != "BRAÇOS")
    # Lettered heavy and slanted as the original: measured again, it is the
    # one emphasized word ("MEUS BRAÇOS FIZERAM" / "ISSO! ELES PODEM TUDO.",
    # the lines as the balloon is wide at their height).
    picture = pymupdf.open(tmp_path / "out.pdf")[0].get_pixmap(dpi=72)
    lettered = cv2.imdecode(np.frombuffer(picture.tobytes("png"), np.uint8), cv2.IMREAD_COLOR)
    [balloon] = balloons.find(lettered, ocr.read(lettered))
    words = emphasis.measure(lettered, balloon)
    plain = emphasis.plain_stroke([words])
    heavy = [[w.stroke >= emphasis.HEAVY * plain and w.slant >= emphasis.SLANT for w in line] for line in words]
    assert heavy == [[False, True, False], [False, False, False, False]]


def slanted_caption_page() -> bytes:
    """A caption box turned 10 degrees, descending to the right, its text
    turned with it (the arrows of page 2)."""
    import math

    drawn = pymupdf.open()
    page = drawn.new_page(width=WIDTH, height=HEIGHT)
    pivot = pymupdf.Point(600, 450)
    turn = pymupdf.Matrix(-10)  # PyMuPDF turns counterclockwise for positive angles
    corners = [pymupdf.Point(x, y) for x, y in ((380, 360), (820, 360), (820, 540), (380, 540))]
    turned = [pivot + (c - pivot) * turn for c in corners]
    page.draw_polyline([*turned, turned[0]], color=(0, 0, 0), fill=(0.55, 0.8, 0.95), width=4)
    font = str(FONT_DIR / FONT)
    for i, line in enumerate(("IN THIS EPIC TALE...", "SEE THE HUMAN TORCH!")):
        width = pymupdf.Font(fontfile=font).text_length(line, fontsize=30)
        page.insert_text((600 - width / 2, 440 + 40 * i), line, fontsize=30, fontfile=font, fontname="c", morph=(pivot, turn))
    picture = page.get_pixmap(dpi=72)
    doc = pymupdf.open()
    doc.new_page(width=WIDTH, height=HEIGHT).insert_image(pymupdf.Rect(0, 0, WIDTH, HEIGHT), stream=picture.tobytes("jpeg"))
    assert math.isclose(turn.b, math.sin(math.radians(-10)), abs_tol=1e-6)
    return doc.tobytes()


def test_a_slanted_text_is_lettered_slanted(tmp_path):
    """Its lines' boxes are taller than its letters: taken for a title, it
    was left in English (page 2). Measured across its lines, it is a
    caption, and its translation is written at its slant."""
    import math

    from doc_translator.pipeline import translate_pdf

    doc = pymupdf.open("pdf", slanted_caption_page())
    data = doc.extract_image(doc[0].get_image_info(xrefs=True)[0]["xref"])["image"]
    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    [caption] = balloons.find(image, ocr.read(image))
    assert 8 <= caption.angle <= 12
    assert caption.line_height < 45 < caption.lines[0].box[3] - caption.lines[0].box[1]

    class Short:
        cache_id = "short"

        def translate_units(self, units):
            return [UnitTranslation("NESTA HISTÓRIA ÉPICA... VEJA O TOCHA HUMANA!", []) for _ in units]

    source = tmp_path / "comic.pdf"
    source.write_bytes(slanted_caption_page())
    assert translate_pdf(source, tmp_path / "out.pdf", Short()).images.balloons == 1
    lines = [line for block in pymupdf.open(tmp_path / "out.pdf")[0].get_text("dict")["blocks"] for line in block.get("lines", [])]
    assert lines
    for line in lines:  # descending to the right, as the original
        dx, dy = line["dir"]
        assert 8 <= math.degrees(math.atan2(dy, dx)) <= 12


def loose_text_page() -> np.ndarray:
    """A panel and, on the page's white around it, a red balloon with white
    letters, a line of lettering, and print: a web address, a page number."""
    drawn = pymupdf.open()
    page = drawn.new_page(width=WIDTH, height=HEIGHT)
    font = str(FONT_DIR / FONT)
    page.draw_rect(pymupdf.Rect(40, 40, 580, 600), color=(0, 0, 0), fill=(0.55, 0.75, 0.9), width=6)
    page.draw_oval(pymupdf.Rect(640, 80, 1120, 380), color=(0, 0, 0), fill=(0.9, 0.1, 0.1), width=5)
    for i, line in enumerate(("CAN ANYTHING THAT", "LIVES DEFEAT THE", "MIGHTY OCTOPUS?")):
        width = pymupdf.Font(fontfile=font).text_length(line, fontsize=30)
        page.insert_text((880 - width / 2, 200 + 34 * i), line, fontsize=30, fontfile=font, fontname="c", color=(1, 1, 1))
    page.insert_text((660, 700), "FANTASY! THRILLS!", fontsize=30, fontfile=font, fontname="c")
    page.insert_text((80, 820), "www.example.com", fontsize=26, fontname="helv")
    page.insert_text((1100, 860), "7", fontsize=26, fontname="helv")
    picture = page.get_pixmap(dpi=72)
    return cv2.imdecode(np.frombuffer(picture.tobytes("png"), np.uint8), cv2.IMREAD_COLOR)


def test_text_on_a_dark_balloon_and_lettering_on_the_page_are_found():
    """Light letters on a dark balloon (the cover's red question mark) and
    lettering on the page's white with nothing around it ("FANTASY!
    THRILLS!", page 2) are texts; print on the page (a web address, a page
    number) is not."""
    image = loose_text_page()
    found = balloons.find(image, ocr.read(image))
    texts = sorted(respace(join([line.text for line in b.lines])).replace(" ", "") for b in found)
    assert texts == ["CANANYTHINGTHATLIVESDEFEATTHEMIGHTYOCTOPUS?", "FANTASY!THRILLS!"]
    red = next(b for b in found if b.lines[0].text.startswith("CAN"))
    blue, green, red_ = red.color
    assert red_ > 180 and green < 80 and blue < 80
    assert min(red.ink) > 200  # lettered again in white


def test_a_line_the_ocr_missed_is_read_again(page_image):
    """The page's OCR can leave out a line of a balloon ("OCTOPUS??" on the
    cover, slanted more than the others; "WITH HIM? HE DIDN'T ANSWER!"):
    letters near the balloon's text that no line holds are read again."""
    from doc_translator.images import missed

    lines = ocr.read(page_image)
    first = balloons.find(page_image, lines)[0]
    assert len(first.lines) >= 2
    left_out = first.lines[-1]
    lines = [line for line in lines if line is not left_out]
    found = balloons.find(page_image, lines)
    balloon = found[0]
    added = missed.complete(page_image, balloon, lines, found)
    assert added is not None
    assert added.text.replace(" ", "") == left_out.text.replace(" ", "")
    assert balloon.lines[-1] is added
    # Nothing else is left out, in it or in the other balloons.
    lines.append(added)
    assert all(missed.complete(page_image, b, lines, found) is None for b in found)


def test_letters_left_out_at_a_lines_end_are_read_with_the_line(monkeypatch):
    """ "DID I DO??", page 22: the OCR read "DID"; the rest, its "I" bold and
    slanted, read alone was "00" and left out, and the translation ended
    "O QUE FOI" before the original "DO??". Read with the line, it is
    "DID I DO??"; a reading that does not hold the line is not taken."""
    from doc_translator.images import missed
    from doc_translator.images.ocr import TextLine

    image = np.full((200, 600, 3), 255, np.uint8)
    lines = [TextLine((100, 40, 400, 74), "I DON'T GET IT! WHAT", 1.0), TextLine((190, 80, 290, 114), "DID", 0.95)]
    balloon = balloons.Balloon(list(lines), (60, 20, 460, 140), (255, 255, 255))
    left_out = (320, 84, 410, 110)
    monkeypatch.setattr(ocr, "read_line", lambda crop: ("DID I DO??", 0.85))
    longer = missed._line_continued(image, balloon, left_out)
    assert longer is not None and longer.text == "DID I DO??"
    assert longer.box == (190, 80, 410, 114) and balloon.lines[-1] is longer
    balloon = balloons.Balloon(list(lines), (60, 20, 460, 140), (255, 255, 255))
    monkeypatch.setattr(ocr, "read_line", lambda crop: ("I DO??", 0.9))
    assert missed._line_continued(image, balloon, left_out) is None
    # Letters on no line's row are not one's end.
    assert missed._line_continued(image, balloon, (320, 150, 410, 176)) is None


def test_a_text_the_translation_leaves_as_it_is_keeps_its_letters(tmp_path):
    """A number, a name, a web address: erased and lettered again the same,
    it would only lose the original lettering."""
    from doc_translator.pipeline import translate_pdf

    class KeepsTheCaption:
        cache_id = "keeps"

        def translate_units(self, units):
            return [UnitTranslation(u.text if "LAB" in u.text else "TRADUZIDO", []) for u in units]

    source = tmp_path / "comic.pdf"
    source.write_bytes(comic_page())
    result = translate_pdf(source, tmp_path / "out.pdf", KeepsTheCaption())
    assert result.images.balloons == 2
    assert "LAB" not in pymupdf.open(tmp_path / "out.pdf")[0].get_text()  # not lettered again


def test_a_translation_moves_up_or_down_where_its_balloon_is_wider():
    """A balloon wide at its top and narrow at its bottom ("AW, SHADDUP!",
    page 3): centered on the original text, the long last word fell on the
    narrow part and the translation was lettered small; a line higher, it
    fits larger."""
    from doc_translator.images import typeset
    from doc_translator.images.ocr import TextLine

    mask = np.zeros((400, 600), np.uint8)
    mask[40:200, 100:400] = 255  # wide
    mask[200:330, 200:300] = 255  # narrow
    lines = [TextLine((130, 60 + 37 * i, 370, 97 + 37 * i), "WORDS", 1.0) for i in range(7)]
    balloon = balloons.Balloon(lines, (100, 40, 399, 329), (255, 255, 255), mask=mask, cap_height=22.0)
    page = pymupdf.open().new_page(width=600, height=400)
    typeset.prepare(page)
    assert typeset.write(page, balloon, "AH, CALA A BOCA! QUEM ESPERAVA O INTERROMPEDOR?", 1.0) >= 0.9


def test_a_lines_last_word_set_apart_by_the_art_is_joined_to_it():
    """A caption crossed by a fist ("LIKE A MAN POSSESSED, PETER ... PARKER",
    page 15) is two regions, "PARKER" alone in one: without an end mark, on
    the row of a line without one, of the caption's color and letters, it is
    that line's end. A sound beside a balloon ("UGH!") ends with its mark
    and stays apart."""
    from doc_translator.images.ocr import TextLine

    def open_balloon(*lines):
        room = np.zeros((400, 1200), np.uint8)
        for line in lines:
            x0, y0, x1, y1 = line.box
            room[y0:y1, x0:x1] = 255
        box = balloons._box(list(lines))
        return balloons.Balloon(list(lines), box, (180, 204, 252), open=True, room_mask=room, cap_height=22.0)

    caption = open_balloon(
        TextLine((199, 204, 763, 240), "LIKE A MAN POSSESSED,PETER", 1.0),
        TextLine((194, 238, 738, 275), "RACES HOME TO THE PRIVACY OF", 1.0),
        TextLine((553, 275, 827, 306), "HIS ROOM,AND...", 1.0),
    )
    parker = open_balloon(TextLine((885, 206, 1025, 238), "PARKER", 1.0))
    ugh = open_balloon(TextLine((885, 240, 985, 274), "UGH!", 1.0))
    found = balloons._fragments_joined([caption, parker, ugh])
    assert [respace(join([line.text for line in b.lines])) for b in found] == [
        "LIKE A MAN POSSESSED,PETER PARKER RACES HOME TO THE PRIVACY OF HIS ROOM,AND...",
        "UGH!",
    ]
    assert found[0].room_mask[220, 950]


def test_a_long_word_is_broken_where_the_balloon_is_narrow():
    """"INTERROMPESSE?" in a narrow balloon was lettered small, room left
    below: broken between syllables, as a comic does ("SPIDER-" / "MAN",
    "DIS-" / "COVERS"), the letters are larger. A word with its own hyphen
    breaks there ("HOMEM-" / "ARANHA")."""
    from doc_translator.images import typeset

    hyphenate = typeset.hyphenator("pt_BR")
    if hyphenate is None:
        pytest.skip("no hyphenation dictionaries")
    assert [p for p, *_ in typeset._pieces("HOMEM-ARANHA", 0, hyphenate)] == ["HOMEM-", "ARANHA"]
    assert "".join(p for p, *_ in typeset._pieces("INTERROMPESSE?", 0, hyphenate)) == "INTERROMPESSE?"
    from doc_translator.images.ocr import TextLine

    mask = np.zeros((500, 400), np.uint8)
    mask[40:460, 100:300] = 255
    lines = [TextLine((130, 60 + 37 * i, 270, 97 + 37 * i), "WORDS", 1.0) for i in range(10)]
    balloon = balloons.Balloon(lines, (100, 40, 299, 459), (255, 255, 255), mask=mask, cap_height=22.0)
    text = "QUEM ESPERAVA QUE ELE INTERROMPESSE?"
    page = pymupdf.open().new_page(width=400, height=500)
    typeset.prepare(page)
    plain = typeset.write(page, balloon, text, 1.0)
    page = pymupdf.open().new_page(width=400, height=500)
    typeset.prepare(page)
    assert typeset.write(page, balloon, text, 1.0, hyphenate=hyphenate) >= plain + 0.1
    assert any(t.endswith("-") for t in page.get_text().split())


def _lettered_lines(page: pymupdf.Page) -> list[str]:
    rows: dict[int, list] = {}
    for x0, y0, _, _, word, *_ in page.get_text("words"):
        rows.setdefault(round(y0), []).append((x0, word))
    return [" ".join(w for _, w in sorted(row)) for _, row in sorted(rows.items())]


def test_the_lines_take_the_balloons_shape():
    """Filled from the top, the lines kept the original text's place and were
    ragged; in a round balloon they are short at its top and bottom and long
    at its middle, as a letterer writes them, and a short word ("O", "DE")
    ends no line."""
    from doc_translator.images import typeset
    from doc_translator.images.ocr import TextLine

    mask = np.zeros((420, 520), np.uint8)
    cv2.ellipse(mask, (260, 210), (240, 190), 0, 0, 360, 255, -1)
    lines = [TextLine((120, 110 + 40 * i, 400, 146 + 40 * i), "WORDS", 1.0) for i in range(5)]
    balloon = balloons.Balloon(lines, (20, 20, 500, 400), (255, 255, 255), mask=mask, cap_height=22.0)
    page = pymupdf.open().new_page(width=520, height=420)
    typeset.prepare(page)
    text = "EU ACHO QUE SE O QUARTETO FANTÁSTICO PODE SER DERROTADO E VOLTAR, O HOMEM-ARANHA TAMBÉM PODE!"
    assert typeset.write(page, balloon, text, 1.0) == 1.0
    lettered = _lettered_lines(page)
    widths = [typeset._font().text_length(line, fontsize=10) for line in lettered]
    middle = max(widths[1:-1])
    assert len(lettered) >= 4 and widths[0] < middle and widths[-1] < middle
    assert not any(re.search(r"(?:^|\s)\w{1,2}$", line) for line in lettered[:-1])


def test_a_line_read_below_the_engines_cut_is_read_again(monkeypatch):
    """The engine drops lines it reads less surely than 0.5: "US INTO ONE",
    read "OE" (0.48, Iron Man page 4), was neither translated nor erased.
    Every line comes back and is read again alone, in its box too (with
    room, small letters take in some of the next line); still unsure, it
    is dropped. No line is turned upside down."""
    from doc_translator.images import ocr as ocr_

    class Engine:
        def __call__(self, image, use_det=None, use_cls=None):
            assert use_cls is False
            if use_det is False:
                tight = image.shape[0] <= 30
                return [["US INTO ONE", 0.94 if tight else 0.83]], None
            return [[[[10, 10], [90, 10], [90, 40], [10, 40]], "OE", 0.48]], None

    monkeypatch.setattr(ocr_, "_engine", lambda: Engine())
    assert [line.text for line in ocr_.read(np.full((60, 120, 3), 255, np.uint8))] == ["US INTO ONE"]

    class Unsure(Engine):
        def __call__(self, image, use_det=None, use_cls=None):
            if use_det is False:
                return [["OE", 0.3]], None
            return [[[[10, 10], [90, 10], [90, 40], [10, 40]], "OE", 0.48]], None

    monkeypatch.setattr(ocr_, "_engine", lambda: Unsure())
    assert ocr_.read(np.full((60, 120, 3), 255, np.uint8)) == []


def test_small_letters_are_read_in_the_page_enlarged_too(monkeypatch):
    """Iron Man's letters, 17 pixels tall: the detector leaves out whole
    lines ("UNDERSTUDIES?", "THE BUILDING!") it finds in the page enlarged.
    Its lines are added where the page's are not, and one read more surely
    takes the place of the page's; Spider-Man's, 37 pixels, are read once."""
    from doc_translator.images import ocr as ocr_

    def quad(x0, y0, x1, y1):
        return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]

    calls = []

    class Engine:
        def __call__(self, image, use_det=None, use_cls=None):
            scale = image.shape[0] // 100
            calls.append(scale)
            found = [[quad(10, 10, 90, 27), "SERIOUSLY,", 0.97], [quad(10, 30, 90, 47), "RHOOES?", 0.9]]
            if scale == 2:
                found = [[[[x * 2, y * 2] for x, y in box], text, score] for box, text, score in found]
                found[1][1:] = ["RHODES?", 0.99]
                found.append([quad(20, 100, 180, 134), "UNDERSTUDIES?", 0.94])
            return found, None

    monkeypatch.setattr(ocr_, "_engine", lambda: Engine())
    lines = ocr_.read(np.full((100, 120, 3), 255, np.uint8))
    assert [line.text for line in lines] == ["SERIOUSLY,", "RHODES?", "UNDERSTUDIES?"]
    assert lines[2].box == (10, 50, 90, 67)  # in the page's pixels
    calls.clear()

    class Large(Engine):
        def __call__(self, image, use_det=None, use_cls=None):
            calls.append(image.shape[0])
            return [[quad(10, 10, 300, 47), "SERIOUSLY,", 0.97]], None

    monkeypatch.setattr(ocr_, "_engine", lambda: Large())
    ocr_.read(np.full((100, 400, 3), 255, np.uint8))
    assert calls and set(calls) == {100}  # the page and its negative, not enlarged


def test_a_comics_own_words_are_not_cut_into_rare_ones():
    """A name no dictionary has ("ULTRON", "BHANG") was cut into rare words
    ("ULT RON", "B HANG"), and translated so. A word the OCR read set apart
    twice in the comic is one of its words, kept whole; words read joined
    are still parted ("ULTRON'SCOMING!"), and a run read once ("THEWALL")
    is no word of it."""
    from doc_translator.images.text import own_words

    texts = ["ULTRON", "WAIT! THAT'S NOT ULTRON...IT'S", "DR. BHANG...I NEED", "THAT DR.BHANG IS", "UP THEWALL"]
    own = own_words(texts)
    assert own == {"ultron", "bhang"}
    assert respace("ULTRON'SCOMING!", own=own) == "ULTRON'S COMING!"
    assert respace("DR.BHANG...INEED", own=own) == "DR.BHANG...I NEED"
    assert respace("UP THEWALL", own=own) == "UP THE WALL"
    assert respace("THEULTRONAGENDA", own=own) == "THE ULTRON AGENDA"


def _ellipse(shape, center, axes) -> np.ndarray:
    mask = np.zeros(shape, np.uint8)
    cv2.ellipse(mask, center, axes, 0, 0, 360, 255, -1)
    return mask > 0


def test_balloons_touching_each_other_part_between_their_texts():
    """Three balloons overlapping, no outline between them (Iron Man page 3):
    one region. Its texts are side by side and one above the other at once,
    and a straight cut between them kept no side: each pixel goes to the
    text nearest to it."""
    from doc_translator.images.ocr import TextLine

    shape = (260, 640)
    left, middle, right = _ellipse(shape, (110, 80), (90, 60)), _ellipse(shape, (300, 150), (110, 80)), _ellipse(shape, (520, 110), (100, 80))
    whole = left | middle | right

    def lines(x0, x1, y0, rows):
        return [TextLine((x0, y0 + 18 * i, x1, y0 + 18 * i + 16), "TEXT", 1.0) for i in range(rows)]

    # The left text's last line reaches below the middle text's first.
    groups = [lines(60, 160, 40, 5), lines(230, 380, 100, 6), lines(460, 590, 60, 6)]
    parts = balloons._parts(whole, groups)
    for part, own, others in zip(parts, (left, middle, right), ((middle, right), (left, right), (left, middle))):
        alone = own & ~others[0] & ~others[1]
        assert (part & alone).sum() > 0.9 * alone.sum()
    assert not (parts[0] & parts[1]).any() and sum(p.sum() for p in parts) == whole.sum()


def test_a_balloons_tail_does_not_make_it_open():
    """A long tail widens a balloon's box: it filled 53% of it (Iron Man
    page 3), as a region leaked into the panel does. The tail, thinner than
    a line, is left out of the measure."""
    from doc_translator.images.ocr import TextLine

    image = np.full((300, 300, 3), 40, np.uint8)
    inside = _ellipse((300, 300), (120, 100), (90, 70))
    tail = np.zeros((300, 300), np.uint8)
    cv2.line(tail, (170, 150), (290, 290), 255, 6)
    inside |= tail > 0
    image[inside] = 255
    lines = [TextLine((70, 70 + 18 * i, 170, 86 + 18 * i), "TEXT", 1.0) for i in range(4)]
    ys, xs = np.nonzero(inside)
    assert len(xs) / ((xs.max() - xs.min()) * (ys.max() - ys.min())) < balloons.MIN_FILL
    assert not balloons._balloon(image, lines, inside).open


def test_balloons_joined_by_a_neck_are_two_texts():
    """Two balloons joined by a neck, nothing between their lines ("...ENOUGH
    TIME ON UNDERSTUDIES?" over "CHILDREN! PROTECT YOUR FATHER!", Iron Man
    page 3): the gap between them is much wider than their lines'."""
    from doc_translator.images.ocr import TextLine

    first = [TextLine((100, 17 * i, 200, 17 * i + 18), "TEXT", 1.0) for i in range(5)]
    second = [TextLine((120, 97 + 17 * i, 220, 97 + 17 * i + 18), "TEXT", 1.0) for i in range(3)]
    assert balloons._paragraphs(first + second) == [first, second]
    # One text, its lines evenly apart, stays whole.
    even = [TextLine((100, 17 * i, 200, 17 * i + 18), "TEXT", 1.0) for i in range(8)]
    assert balloons._paragraphs(even) == [even]


def test_light_letters_are_read_in_the_pages_negative():
    """Light print on a dark box (Iron Man's recap, page 2) is read in
    pieces ("ndustrialistTonyStark was"), whole in the page's negative: the
    negative's line takes the place of its pieces where its letters are
    lighter than their ground."""
    from doc_translator.images import ocr as ocr_

    def quad(x0, y0, x1, y1):
        return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]

    image = np.full((60, 400, 3), 255, np.uint8)
    image[10:40, 10:390] = 40  # the dark box
    image[18:32, 20:380:6] = 250  # its light letters

    class Engine:
        def __call__(self, crop, use_det=None, use_cls=None):
            if crop[25, 22, 0] < 100:  # the negative: its letters dark
                return [[quad(15, 12, 385, 38), "Billionaire playboy and genius industrialist", 0.96]], None
            return [[quad(15, 12, 150, 38), "Billionaire", 0.95], [quad(160, 12, 385, 38), "ndustrialist", 0.9]], None

    monkeypatch_engine = Engine()
    original = ocr_._engine
    ocr_._engine = lambda: monkeypatch_engine
    try:
        lines = ocr_.read(image)
    finally:
        ocr_._engine = original
    assert [line.text for line in lines] == ["Billionaire playboy and genius industrialist"]


def test_prose_on_a_dark_ground_is_the_comics_text():
    """A recap page's prose, in both cases, in a box over a pattern: a line
    of print long enough is the comic's text, not the scene's (a sign). Its
    lines are one paragraph by their places; a credits list's lines, as
    long as each item, are an item each, lettered from the left."""
    from doc_translator.images.ocr import TextLine

    image = np.full((400, 700, 3), (90, 40, 20), np.uint8)
    paragraph = [TextLine((50, 20 + 24 * i, 650, 42 + 24 * i), "a line of the recap that fills the box", 1.0) for i in range(3)]
    paragraph.append(TextLine((200, 92, 500, 114), "and its last line, shorter", 1.0))
    credits = [
        TextLine((50, 200, 400, 222), "Writers_Dan Slott and Christos Gage", 1.0),
        TextLine((50, 226, 250, 248), "Artist_Francesco Manna", 1.0),
        TextLine((50, 252, 500, 274), "Assistant Editor_Shannon Andrews Ballesteros", 1.0),
    ]
    sign = TextLine((50, 330, 120, 352), "Exit", 1.0)
    assert balloons._prose(paragraph[0].text) and not balloons._prose(sign.text)
    assert not balloons._prose("WAIT! THAT'S NOT ULTRON...IT'S MACHINE MAN!")  # lettering
    blocks = balloons._prose_blocks(image, paragraph + credits)
    assert sorted(len(b.lines) for b in blocks) == [1, 1, 1, 4]
    assert all(b.open and b.textured for b in blocks)
    # Set at one height: one OCR box is taller than the next.
    assert len({b.print_height for b in blocks}) == 1 and blocks[0].print_height == 22
    assert [b.left for b in blocks if len(b.lines) == 1] == [True] * 3
    assert not next(b for b in blocks if len(b.lines) == 4).left


def test_print_keeps_its_case_and_its_names():
    """Print is set in both cases: a capital in a run starts a word
    ("IronManCreatedby"), and a word starting with one is a name
    ("Ballesteros" was "Ball ester os"; "Lozano", "I oz a no"), unless it is
    ordinary words ("Thankstohis")."""
    assert respace("IronManCreatedbyStanLee,") == "Iron Man Created by Stan Lee,"
    assert respace("Assistant Editor_shannonAndrews Ballesteros") == "Assistant Editor_shannon Andrews Ballesteros"
    assert respace("Cover_AlexanderLozano") == "Cover_Alexander Lozano"
    assert respace("Larry Stroman,") == "Larry Stroman,"
    assert respace("ThankstohisteamatStarkunlimited,") == "Thanks to his team at Stark unlimited,"
    assert respace("kidnappedduringa routine") == "kidnapped during a routine"


def test_a_pages_print_is_set_at_one_size():
    """A credits list's items, each measured and sized alone, were each of a
    size (Iron Man page 2). Measured, a block's size draws nothing; and no
    block of a box is set larger than its one needing the smallest."""
    from doc_translator.images import typeset
    from doc_translator.images.ocr import TextLine
    from doc_translator.modes.comic import _print_set_alike
    from doc_translator.translators.base import Unit

    def item(y, text, cap):
        return balloons.Balloon(
            [TextLine((50, y, 50 + 14 * len(text), y + 24), text, 1.0)], (50, y, 50 + 14 * len(text), y + 24),
            (90, 40, 20), open=True, cap_height=cap, textured=True, left=True,
        )

    short, long = item(20, "Artist_Francesco Manna", 15.0), item(60, "Writers_Dan Slott", 19.0)
    page = pymupdf.open().new_page(width=800, height=300)
    typeset.prepare(page)
    assert typeset.write(page, short, "Artista: Francesco Manna", 1.0, draw=False) <= 1.0
    assert not page.get_text("words")
    written = [(short, None, Unit("Artista: Francesco Manna")), (long, None, Unit("Roteiristas: Dan Slott e Christos Gage, Jr."))]
    sizes = _print_set_alike(page, written, [[], []], 1.0, None)
    assert list(sizes) == [0]  # one box
    largest = sizes[0]
    assert short.cap_height == long.cap_height == 17.0
    assert largest == min(typeset.write(page, b, u.text, 1.0, draw=False) for b, _, u in written)
    assert typeset.write(page, short, "Artista: Francesco Manna", 1.0, largest=largest) <= largest


def test_a_paragraph_of_print_fills_its_box_as_print_does():
    """A recap's paragraph set as a balloon's (centered, shaped, in the
    original lines' height) was small in the middle of its box (Iron Man
    page 2): it is set from its box's top, in its width, its lines justified
    and its last centered, as large as fits down to the next paragraph."""
    from doc_translator.images import typeset
    from doc_translator.images.ocr import TextLine

    lines = [TextLine((40, 20 + 28 * i, 760, 40 + 28 * i), "the recap's line", 1.0) for i in range(3)]
    paragraph = balloons.Balloon(
        lines, (40, 20, 760, 130), (90, 40, 20), open=True, cap_height=14.0, textured=True, pitch=28.0
    )
    page = pymupdf.open().new_page(width=800, height=300)
    typeset.prepare(page)
    text = "Tony está vivendo seu pior pesadelo: ele acredita que é apenas uma simulação do verdadeiro Tony Stark!"
    step = typeset.write(page, paragraph, text, 1.0)
    assert step >= 0.9
    # Sized by its lines' height, not by its measured "capitals" (its small
    # letters, most of them): set by those, it was at 0.6 of its size.
    sizes = {round(span["size"]) for block in page.get_text("dict")["blocks"] for l in block["lines"] for span in l["spans"]}
    assert sizes == {round(20 * typeset.PRINT_SIZE_PER_LINE * step)}
    words = page.get_text("words")
    rows: dict[int, list] = {}
    for x0, y0, x1, _, *_ in words:
        rows.setdefault(round(y0), []).append((x0, x1))
    rows_ = [sorted(row) for _, row in sorted(rows.items())]
    assert min(y0 for _, y0, *_ in words) < 30  # from the box's top
    first = rows_[0]
    assert first[0][0] == pytest.approx(40, abs=1) and first[-1][1] == pytest.approx(760, abs=3)  # justified
    if len(rows_) > 1:
        last = rows_[-1]
        assert abs((last[0][0] + last[-1][1]) / 2 - 400) < 3  # centered


def test_a_word_no_list_has_is_not_cut_into_letters():
    """A sound lettered across two lines ("SUH-" / "WEET!") is read joined,
    "SUHWEET!": cut into "S UH WE ET", it was translated "SUH, NÓS ET!". A
    cut leaving a letter alone that is no word is not taken."""
    assert respace("SUHWEET!") == "SUHWEET!"
    assert respace("THEX-RAYSSHOW") == "THE X-RAYS SHOW"
    assert respace("IDIDIT!MYARMSDIDIT!") == "I DID IT!MY ARMS DID IT!"


def test_the_ocr_leaves_cores_to_the_rest_of_the_machine():
    """On every core the desktop stalls while a comic is read, to save 3%
    of the time; the OCR's sessions run on OCR_THREADS."""
    engine = ocr._engine()
    for model in (engine.text_det, engine.text_rec):
        session = next(v for v in vars(model).values() if hasattr(v, "session")).session
        assert session.get_session_options().intra_op_num_threads == ocr.OCR_THREADS

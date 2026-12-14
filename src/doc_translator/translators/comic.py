"""What a comic needs of its translation, beyond a document's (ADR 0008):
its characters read first, their names written as the target language's
editions do, the story's own words alike in every balloon, translations no
longer than a balloon holds, interjections as the target's comics letter
them, and capitals where the comic is lettered in capitals.

`ComicStory` is made by `LLMTranslator` when the texts are balloons; the
translator asks it for the prompts' description (`brief`), the names and
words of the story (`glossary`), and each translation's last touches
(`shorter`, `finish`). The rest of the translation is a document's.
"""

import json
import logging
import re

from ..spelling import Spelling
from ..terms import repeated_phrases
from .base import Glossary
from .checks import SHORT_TEXT, as_faithful, copied_words, fold, severity
from .llm import TERM_LINE, LLMError, LLMTranslator, _excerpt

log = logging.getLogger(__name__)

# A comic's balloons are short and a scene runs over pages: three balloons
# did not say who was speaking or what was going on ("arms" written as
# "pernas"). About two pages before, and the next balloons (an answer tells
# what a question meant).
STORY_CONTEXT = 30
STORY_FOLLOWING = 6

# A comic's repeated phrases (ADR 0008): names or words?
NAMES_PROMPT = """These phrases recur in a comic book's balloons. For each, say \
whether it is a PERSON's own name (first name, surname), the NAME of a \
character, place, team, organization or named thing, or common WORDS.
Answer one line per phrase, in the same order, as:
Peter Parker => PERSON
Doctor Doom => NAME
Secret Formula => WORDS

Phrases, each with an example of use:
{phrases}"""

# A comic read whole before it is translated (ADR 0008): who its characters
# are. Without it the model wrote "A SUPER-HERÓI" for Spider-Man.
CAST_PROMPT = """Below is part {part} of {parts} of a comic book's text \
(speech balloons and captions, in reading order). List its characters, \
those who appear and those who are named, and the teams and newspapers it \
names, adding to the list so far: for each, the name as written; the name \
{target} editions of the comic give it ("local"; for a famous character, \
the name its {target} readers know; a person's own name, as written: \
"Peter Parker"); the gender ("male", "female", "group" or "unknown"); the \
other names the text calls them by (a short form, a nickname, a title with \
the name), each as written and as {target} editions write it; in a few \
words who they are (their role); and whether the name is a proper name \
("Spider-Man", "Aunt May": true) or only a role or a description ("the \
governor", "a guard": false). Keep the entries of the list so far, \
completing them.
List also the story's own words for its things that recur (a character's \
powers, devices, weapons: "spider sense", "web", "mechanical arms"), each \
as written and as {target} editions of the comic translate it, to write \
them alike in every balloon.
Answer with {{"characters": [{{"name": "...", "local": "...", "gender": "...", "aliases": [{{"written": "...", "local": "..."}}], "proper_name": true, "about": "..."}}], "terms": [{{"written": "...", "local": "..."}}]}}.

List so far:
{known}
{terms}

Text:
{text}"""
CAST_CHARS = 6000  # text read per call
STORY_TERM_USES = 2  # a word of the story is used this many times at least
CAST_SIZE = 25  # characters kept in the list
# The list is the answer's bulk: 1500 tokens cut it short ("Could not
# read the comic's characters"), Iron Man 019 read with either model, and
# every balloon was translated without it ("ABELHA" for Wasp). Its fields
# are kept short by the answer's schema, and a cut answer keeps the
# characters it gave whole.
CAST_TOKENS = 2500
CAST_ALIASES = 4
CAST_ABOUT = 60  # letters saying who a character is
CAST_TERMS = 20

# Balloons read from a comic's pages (ADR 0008).
COMIC_STYLE = (
    "The texts are a comic book's speech balloons, thought balloons and narration captions, in "
    "reading order. Translate speech as the spoken {target} of {target} comics: natural and "
    "colloquial, short and lively, keeping exclamations and the tone; captions as narration. Say "
    "what an idiom or slang means, as a {target} speaker would say it, never word for word. Write no "
    "more than the original says: a balloon has no room for more. Write the names of characters, "
    "teams and newspapers as {target} editions of comics do (the list of characters gives them), and "
    "people's own names as in the original. Words for a character (hero, villain, adjectives, "
    "articles) agree with the character's gender. The texts come from OCR: a letter may be misread "
    "(\"L MUST\" for \"I MUST\"), and words wrongly joined or split (\"CARELESS\" for \"CARE LESS\", "
    "\"MACK ERAL\" for \"MACKEREL\"): read them as the sentence means them."
)



class ComicStory:
    """A comic's characters, names and words, read from all its balloons
    with `translator`'s model and fast engine."""

    def __init__(self, translator: LLMTranslator) -> None:
        self.translator = translator
        # Each name of a character, as written -> as the target language's
        # editions write it (the cast sheet's, confirmed).
        self.cast_names: dict[str, str] = {}
        # The story's own words for its things, as written -> translated
        # ("web" -> "teia"), from the cast sheet's reading.
        self.story_terms: dict[str, str] = {}
        # Lettered in capitals, the whole comic: the OCR reads some letters
        # small ("ow!", "GOT You!").
        self.capitals = False
        self.context_units, self.following_units = STORY_CONTEXT, STORY_FOLLOWING

    def brief(self, texts: list[str]) -> str:
        """The comic's style and its cast sheet, for every prompt."""
        self.capitals = _upper_share(" ".join(texts)) >= COMIC_CAPITALS
        return "\n".join(part for part in (self.translator._format(COMIC_STYLE), self.read_cast(texts)) if part)

    def glossary(self, texts: list[str], glossary: Glossary) -> Glossary:
        """`glossary` with the characters' names, as the editions write them
        or kept, and the story's words."""
        if self.cast_names:
            # As the cast sheet writes them: the OCR's "SPIDER MAN" and
            # "DR.OCTOPUS" are "SPIDER-MAN" and "DR. OCTOPUS".
            things = self.things(list(self.cast_names), texts)
            names = {n: local for n, local in self.cast_names.items() if n not in things}
            names.update(self._short_forms(names, texts))
            written = names_written(list(names), texts)
            # Written without its article ("THE HUMAN TORCH": "HUMAN TORCH"),
            # a name is translated without one ("O TOCHA HUMANA" would be
            # "O O TOCHA HUMANA").
            local = {form: re.sub(r"^(?:o|a|os|as)\s+", "", names[name], flags=re.I) if not re.match(r"(?:the|a|an)\s", form, re.I) else names[name] for form, name in written.items()}
            keep = [form for form, name in local.items() if fold(form) == fold(name)]
            terms = {form: name.upper() if form.isupper() else name for form, name in local.items() if fold(form) != fold(name)}
            log.info("Characters' names kept: %s; written as the editions do: %s", keep, terms)
            glossary = glossary.merged(Glossary(keep=keep, terms=terms))
            glossary.keep[:] = [k for k in glossary.keep if k.lower() not in {t.lower() for t in terms}]
        if self.story_terms:
            # Written alike in every balloon: the model wrote Doctor
            # Octopus' arms "BRAÇOS" and "MÃOS", and left "WEB" in English.
            # Words a text uses once tell nothing of a story's habits.
            forms = names_written(list(self.story_terms), texts)
            uses = {name: sum(len(re.findall(rf"(?<![\w-]){re.escape(form)}(?![\w-])", t, re.I)) for t in texts for form, n in forms.items() if n == name) for name in self.story_terms}
            # A name the cast sheet lists is written as the names are
            # ("HUMAN TORCH" was a word of the story too, "HOMEM-FOGO").
            cast = {fold(n) for n in self.cast_names}
            story = {
                form: self.story_terms[name]
                for form, name in forms.items()
                if uses[name] >= STORY_TERM_USES and form.lower() not in {k.lower() for k in glossary.kept()} and fold(name) not in cast
            }
            story = {form: local.upper() if form.isupper() else local for form, local in story.items()}
            log.info("Words of the story: %s", story)
            glossary = glossary.merged(Glossary(terms=story))
        return glossary

    def finish(self, text: str, translation: str) -> str:
        """`translation` with its interjections as the target's comics letter
        them, in capitals where the comic is."""
        translation = interjected(text, translation, self.translator.languages.comic_interjections)
        # Lettered in capitals: "GOT You!" (the OCR's "You") was written
        # "Você me tem!" in a comic all in capitals.
        # Print in it (a recap page's prose) keeps its case.
        return translation.upper() if self.capitals and _upper_share(text) >= COMIC_CAPITALS else translation

    def things(self, names: list[str], texts: list[str]) -> set[str]:
        """The names of `names` that are things, not someone: words of the
        source language used as things (`common_nouns`), or that the fast
        engine translates in every text that has them ("FELLA" of "DON'T BE
        SHY, FELLA!" is "cara"; "CHARLIE" stays "Charlie")."""
        source = self.translator._load_source_spelling()
        found = common_nouns(names, texts, source)
        words = {n: w for n in names if n not in found and (w := _one_word(n)) and source is not None and source.has(w)}
        if not words:
            return found
        patterns = {n: re.compile(rf"(?<![\w-]){re.escape(w)}(?![\w-])", re.I) for n, w in words.items()}
        asked = list(dict.fromkeys(t for t in texts for p in patterns.values() if p.search(t)))
        if not asked or (engine := self.translator._load_reference(Glossary())) is None:
            return found
        translated = dict(zip(asked, engine.translate(asked)))
        for name, pattern in patterns.items():
            if not any(pattern.search(translated[t]) for t in asked if pattern.search(t)):
                found.add(name)
        if found:
            log.info("Named as characters but translated as things: %s", sorted(found))
        return found

    def _short_forms(self, names: dict[str, str], texts: list[str]) -> dict[str, str]:
        """The short forms of `names` the texts use ("THE TORCH'S LECTURE"),
        each with the word of the name's translation that the fast engine
        writes for it ("Tocha" of "Tocha Humana"); kept as written when the
        name is ("Torch" of "Human Torch")."""
        found = {}
        for short in short_forms(list(names), texts):
            full = next(n for n in names if re.search(rf"\b{re.escape(short)}$", n.strip(), re.I))
            local = names[full]
            if fold(local) == fold(full):
                found[short] = short
                continue
            engine = self.translator._load_reference(Glossary())
            said = {fold(w) for w in re.findall(r"[^\W\d_]+", engine.translate([f"The {short.lower()}."])[0])} if engine else set()
            # Its words, not its article ("A" of "A Tocha Humana", "A tocha.").
            words = [w for w in re.findall(r"[^\W\d_]{3,}", local) if fold(w) not in self.translator.languages.target_function_words]
            if word := next((w for w in words if fold(w) in said), None):
                found[short] = word
        return found

    def read_cast(self, texts: list[str]) -> str:
        """The comic's characters, read from all its text in parts: one line
        each, with its gender, for every batch's prompt."""
        parts, current = [], ""
        for text in texts:
            if current and len(current) + len(text) > CAST_CHARS:
                parts.append(current)
                current = ""
            current += text + "\n"
        if current:
            parts.append(current)
        everything = fold(" ".join(texts))
        schema = {
            "type": "object",
            "properties": {
                "characters": {
                    "type": "array",
                    "maxItems": CAST_SIZE,
                    "items": {
                        "type": "object",
                        "properties": {
                            "name": {"type": "string"},
                            "local": {"type": "string"},
                            "gender": {"type": "string", "enum": ["male", "female", "group", "unknown"]},
                            "aliases": {
                                "type": "array",
                                "maxItems": CAST_ALIASES,
                                "items": {
                                    "type": "object",
                                    "properties": {"written": {"type": "string"}, "local": {"type": "string"}},
                                    "required": ["written", "local"],
                                },
                            },
                            "proper_name": {"type": "boolean"},
                            "about": {"type": "string", "maxLength": CAST_ABOUT},
                        },
                        "required": ["name", "local", "gender", "aliases", "proper_name", "about"],
                    },
                },
                "terms": {
                    "type": "array",
                    "maxItems": CAST_TERMS,
                    "items": {
                        "type": "object",
                        "properties": {"written": {"type": "string"}, "local": {"type": "string"}},
                        "required": ["written", "local"],
                    },
                },
            },
            "required": ["characters", "terms"],
        }
        cast: list[dict] = []
        terms: dict[str, str] = {}
        for number, text in enumerate(parts, 1):
            known = "\n".join(_cast_line(c) for c in cast) or "(none yet)"
            listed = "Words of the story so far: " + "; ".join(f"{w} => {t}" for w, t in terms.items()) if terms else ""
            task = self.translator._format(CAST_PROMPT, part=number, parts=len(parts), known=known, terms=listed, text=self.translator._asked(text))
            if self.translator.user_context:
                task = f"Said by the user who asked for the translation:\n{self.translator.user_context}\n\n{task}"
            try:
                answer = _whole_json(
                    self.translator._chat(
                        [{"role": "user", "content": task}], schema=schema, max_tokens=CAST_TOKENS, purpose="cast"
                    )
                )
                cast = _written(answer.get("characters") or [], everything)[:CAST_SIZE] or cast
                for term in answer.get("terms") or []:
                    written, local = str(term.get("written", "")).strip(), str(term.get("local", "")).strip()
                    if written and local and fold(written) != fold(local) and _in_text(written, everything):
                        terms.setdefault(written, local)
            except (ValueError, KeyError, LLMError) as error:
                log.warning("Could not read the comic's characters, part %d (%s)", number, error)
        self.story_terms = self.confirmed_names(terms, {}, words=True)
        if not cast:
            return ""
        # Their names, as the target language's editions write them (the
        # user's decision, the human translation's way: "HOMEM-ARANHA",
        # "TOCHA HUMANA"): left to the model, it kept "SPIDER-MAN" in one
        # balloon, and wrote "O FOGO DO TORCEDOR" for the Human Torch called
        # "TORCH" in another. A role is no name: "THE GOVERNOR" is
        # translated as a word.
        self.cast_names = {}
        for c in cast:
            if c.get("proper_name", True) is False:
                continue
            pairs = [(c["name"], c.get("local")), *((a.get("written"), a.get("local")) for a in c.get("aliases") or [] if isinstance(a, dict))]
            for written, local in pairs:
                if isinstance(written, str) and written.strip():
                    local = local.strip() if isinstance(local, str) and local.strip() else written.strip()
                    self.cast_names.setdefault(written.strip(), local)
        self.cast_names = self.confirmed_names(self.cast_names, {str(c["name"]).strip(): str(c.get("about", "")) for c in cast})
        for c in cast:  # the sheet shows the names confirmed
            c["local"] = self.cast_names.get(str(c["name"]).strip(), c.get("local"))
        sheet = "Characters (words for each agree with their gender):\n" + "\n".join(_cast_line(c) for c in cast)
        log.info("%s", sheet.replace("\n", "; "))
        return sheet

    def confirmed_names(self, names: dict[str, str], about: dict[str, str], words: bool = False) -> dict[str, str]:
        """`names` (as written -> as the editions write them, said by the
        model), each confirmed by the fast engine, which renders famous
        names as their readers know them ("Homem-Aranha", "Tocha Humana",
        "Quarteto Fantástico"). Where the two differ, the model chooses
        among both and the name as written: alone it invented
        "HOMEM-AR-ANJO"; the fast engine alone wrote "Dr. Polvo". `words`:
        the story's words ("web": "teia"), not names; the model, reading
        the cast, wrote "WEB" "ARANHA"."""
        engine = self.translator._load_reference(Glossary())
        if engine is None or not names:
            return names
        written = list(names)
        said = dict(zip(written, (t.strip().rstrip(".!") for t in engine.translate(written))))
        confirmed = {}
        for name in written:
            options = list(dict.fromkeys(o for o in (names[name], said.get(name, ""), name) if o))
            if fold(names[name]) == fold(said.get(name, "")):
                confirmed[name] = names[name]
                continue
            who = next((a for n, a in about.items() if fold(n) == fold(name)), "")
            if words:
                task = f'In {self.translator.languages.target} comics, how is the word "{name}" translated?'
            else:
                task = f'In {self.translator.languages.target} editions of comics, how is "{name}"' + (f" ({who.strip()})" if who.strip() else "") + " called?"
            task += " Choose one of: " + "; ".join(f'"{o}"' for o in options) + "."
            schema = {"type": "object", "properties": {"name": {"type": "string", "enum": options}}, "required": ["name"]}
            try:
                confirmed[name] = json.loads(self.translator._chat([{"role": "user", "content": task}], schema=schema, max_tokens=64, purpose="names"))["name"]
            except (ValueError, KeyError, LLMError):
                confirmed[name] = name
            log.info("Name %r: %r chosen among %s", name, confirmed[name], options)
        return confirmed if words else _agreeing(confirmed, said)

    def people(self, texts: list[str]) -> list[str]:
        """The phrases of a comic that are people's own names, kept as in the
        original (ADR 0008): "PETER PARKER". Other names are written as the
        target language's editions do (the cast sheet). In capitals, case
        tells nothing: candidates are found by repetition ("DOCTOR
        OCTOPUS", but also "ARTIFICIAL ARMS"), and the model says which are
        names."""
        candidates = repeated_phrases(texts, self.translator.languages.source_stopwords)
        if not candidates:
            return []
        listing = "\n".join(f'- {phrase} (e.g. "{_excerpt(example.title(), phrase)}")' for phrase, example in candidates.items())
        answer = self.translator._ask_terminology(self.translator._format(NAMES_PROMPT, phrases=listing), len(candidates))
        names = []
        for line in answer.splitlines():
            if (match := TERM_LINE.match(line)) and match.group(2).strip("\"'` *").upper() == "PERSON":
                phrase = match.group(1).strip("\"'`* -")
                names += [c for c in candidates if c.lower() == phrase.lower()]
        log.info("Names kept: %s", names)
        return names

    def shorter(self, text: str, translation: str, reference: str, previous: list[str], glossary: Glossary) -> str:
        """`translation`, or a shorter one when it is much longer than the
        source: a balloon has no more room than the original's letters
        take, and a long translation is lettered small. The human
        translation is shorter than the English (0.92 of its letters,
        against 1.10 for the model's). Taken when shorter, no worse by the
        other checks, and saying what the source says."""
        if _letter_count(text) < SHORT_TEXT or _letter_count(translation) <= LONGER * _letter_count(text):
            return translation
        stop = self.translator.languages.target_function_words | {fold(w) for w in self.translator._kept_words}
        before = severity(text, translation, glossary, self.translator._known, self.translator._spelling)
        copied = copied_words(text, translation) | copied_words(text, reference)
        # Asked to "say the same" shorter, a model rewrote the balloon:
        # "YOU'VE BARELY RECOVERED" became "MAL SAÍ" (I), "THAT'S ON YOUR
        # LUNATIC EX" gained a debt to collect (translategemma, Iron Man
        # 019). Asked to cut words, it keeps who speaks and what happens.
        note = (
            f'A previous translation was too long for the balloon: "{translation}". Shorten it to at '
            f"most {len(text)} characters, dropping only words that add nothing. Keep who speaks to "
            "whom (I, you, he, we: the same person in every verb), who does what, and every fact."
        )
        candidate = self.translator._translate_one(text, previous, glossary, notes=[note])
        if (
            candidate
            and _letter_count(candidate) < _letter_count(translation)
            and severity(text, candidate, glossary, self.translator._known, self.translator._spelling) <= before
            and copied_words(text, candidate) <= copied
            and as_faithful(candidate, translation, reference, stop)
        ):
            log.debug("Shorter: %r -> %r", translation, candidate)
            return candidate
        return translation


def short_forms(names: list[str], texts: list[str]) -> list[str]:
    """The last word of a name of several, where the texts use it alone after
    "the" ("THE TORCH'S LECTURE" for the Human Torch): the name's short
    form. Asked, the model listed it in one run and not in the next, and
    "TORCH" was translated ("TORCIDA")."""
    found = []
    for name in names:
        words = re.findall(r"[^\W\d_]+", name)
        if len(words) < 2 or len(words[-1]) < SHORT_FORM_LETTERS:
            continue
        first, last = re.escape(words[-2]), re.escape(words[-1])
        alone = re.compile(rf"\bthe\s+(?!{first}[\s-]){last}\b", re.I)
        if any(alone.search(text) for text in texts):
            found.append(words[-1])
    return found


# Words before a noun that make it a thing, not someone: "JUST A MOUSE".
# English plural endings, and the singular's ("THIEVES": "thief").
PLURALS = (("ves", "f"), ("ies", "y"), ("es", ""), ("s", ""))
INDEFINITE = re.compile(r"\b(?:a|an|one|some|any|another)\s+$", re.I)


def common_nouns(names: list[str], texts: list[str], source: Spelling | None) -> set[str]:
    """Names of one word that are words of the source language used as
    things: after "a" ("JUST A MOUSE") or plural ("THE STARTLED THIEVES").
    Asked, the model called them proper names; kept, they were "ERA SÓ UM
    MOUSE". Asked alone, the dictionary cannot tell: it has "charlie" and
    "hulk", names the texts use as names ("RELAX, CHARLIE!")."""
    if source is None:
        return set()
    found = set()
    for name in names:
        if not (word := _one_word(name)) or not source.has(word):
            continue
        singular = [word[: -len(end)] + to for end, to in PLURALS if word.endswith(end)]
        plural = any(len(stem) >= 3 and source.has(stem) for stem in singular)
        pattern = re.compile(rf"(?<![\w-]){re.escape(word)}(?![\w-])", re.I)
        after_a = any(INDEFINITE.search(text[: match.start()]) for text in texts for match in pattern.finditer(text))
        if plural or after_a:
            found.add(name)
    return found


def _one_word(name: str) -> str:
    """`name` in lowercase when it is one word, an article and marks around
    it left out ("the Mouse", "Mouse?"); else ""."""
    word = re.sub(r"^(?:the|a|an)\s+", "", name.strip(), flags=re.I).strip(" .,;:!?'\"").lower()
    return word if re.fullmatch(r"[^\W\d_]+", word) else ""


# A short form is a word this long at least ("TORCH"; not "MAY", "MAN").
SHORT_FORM_LETTERS = 4


def names_written(names: list[str], texts: list[str]) -> dict[str, str]:
    """How `texts` write each of `names`, and the name: an article before it
    left out ("the Torch": "TORCH"), a hyphen or a space between its words
    either way, or none after a period ("SPIDER MAN", "DR.OCTOPUS", as the
    OCR reads "SPIDER-MAN" and "DR. OCTOPUS"). Names the texts do not have
    are left out. The name is given back as in `names`, its article too."""
    found: dict[str, tuple[str, str]] = {}
    for name in names:
        bare = re.sub(r"^(?:the|a|an)\s+", "", name.strip(), flags=re.I)
        words = re.findall(r"[^\W_]+(?:['’.][^\W_]+)*\.?", bare)
        if not words:
            continue
        pattern = re.compile(r"(?<![\w-])" + r"[\s-]*".join(re.escape(w) for w in words) + r"(?![\w-])", re.I)
        for text in texts:
            for match in pattern.finditer(text):
                found.setdefault(match.group(0).lower(), (match.group(0), name))
    return dict(found.values())



def interjected(source: str, translation: str, table: tuple[tuple[str, str], ...]) -> str:
    """`translation` with the source's interjections it left as written
    ("OOF! LEVA TODA A MINHA FORÇA") as the target language's comics
    letter them ("UF!"). A source of interjections only is lettered from
    the table whatever the translation ("ow!" was "Oh!")."""
    words = re.findall(r"[^\W\d_]+(?:-[^\W\d_]+)*", source)
    known = {english.lower() for english, _ in table}
    if words and all(w.lower() in known for w in words):
        translation = source
    for english, local in table:
        # A dash after it is a stammer ("WHA--?"), not a compound.
        word = re.compile(rf"(?<![\w-]){re.escape(english)}(?!\w|-\w)", re.I)
        if not word.search(source):
            continue
        translation = word.sub(lambda m: local if m.group(0).isupper() else local.capitalize() if m.group(0)[0].isupper() else local.lower(), translation)
    return translation


def _agreeing(confirmed: dict[str, str], said: dict[str, str]) -> dict[str, str]:
    """`confirmed`, a name holding another ("Human Torch", "Torch") written
    with the other's translation in it. Chosen one by one, the model took
    "Tocha" for "Torch" and "Homem-Fogo" for "The Human Torch": one hero
    by two names. Where the fast engine's two agree ("A Tocha Humana",
    "Tocha"), both are the engine's; otherwise the longer is the one of
    its choices holding the shorter's, if any."""
    agreed = dict(confirmed)
    for long in sorted(confirmed, key=len, reverse=True):
        for short in confirmed:
            if short == long or not _holds_word(long, short):
                continue
            if _holds_word(agreed[long], agreed[short]):
                continue
            if said.get(long) and said.get(short) and _holds_word(said[long], said[short]):
                agreed[long], agreed[short] = said[long], said[short]
            elif said.get(long) and _holds_word(said[long], agreed[short]):
                agreed[long] = said[long]
            else:
                continue
            log.info("Name %r: %r, as %r is %r", long, agreed[long], short, agreed[short])
    return agreed


def _holds_word(text: str, word: str) -> bool:
    return bool(re.search(rf"(?<![\w-]){re.escape(fold(word))}(?![\w-])", fold(text)))

def _whole_json(answer: str) -> dict:
    """`answer` read as JSON; one cut short (the token limit) gives what
    it holds whole: its open strings, arrays and objects are dropped back
    to the last complete item, and closed."""
    try:
        return json.loads(answer)
    except ValueError:
        pass
    # Where each item ended, and the brackets open there.
    ends: list[tuple[int, str]] = []
    stack, quoted, escaped = [], False, False
    for i, char in enumerate(answer):
        if quoted:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                quoted = False
            continue
        if char == '"':
            quoted = True
        elif char in "[{":
            stack.append("]" if char == "[" else "}")
        elif char in "]}" and stack:
            stack.pop()
            ends.append((i + 1, "".join(reversed(stack))))
    for end, closing in reversed(ends):
        try:
            return json.loads(answer[:end] + closing)
        except ValueError:
            continue
    raise ValueError("no JSON in the answer")


def _in_text(name: str, text: str, by_word: bool = False) -> bool:
    """`name` is written in `text` (folded): its letters, with or without
    spaces and stops between them (the OCR's "JO CASTA" for "JOCASTA",
    "DR.BHANG"), or, `by_word`, one of its words of NAME_WORD letters at
    least ("HOWARD" for Howard Stark; not "DR.")."""
    words = re.findall(r"[^\W_]+", fold(name))
    letters = "".join(words)
    wanted = [r"[\s.'-]*".join(map(re.escape, letters))] + [re.escape(w) for w in words if by_word and len(w) >= NAME_WORD]
    return bool(words) and any(re.search(rf"(?<![^\W_]){w}(?![^\W_])", text) for w in wanted)


NAME_WORD = 4


def _written(characters: list, text: str) -> list[dict]:
    """The `characters` the comic's `text` names, by their name or another
    one, with only the names it writes: the 8B model, reading Iron Man
    019, listed Bruce Banner and Helen Cho, who are not in it."""
    found = []
    for c in characters:
        if not isinstance(c, dict) or not str(c.get("name", "")).strip():
            continue
        aliases = [a for a in c.get("aliases") or [] if isinstance(a, dict) and _in_text(str(a.get("written", "")), text)]
        if _in_text(str(c["name"]), text, by_word=True) or aliases:
            found.append({**c, "aliases": aliases})
    return found


def _cast_line(character: dict) -> str:
    about = str(character.get("about", "")).strip()
    name, local = str(character["name"]).strip(), str(character.get("local") or "").strip()
    named = f"{name} ({local})" if local and fold(local) != fold(name) else name
    return f"- {named}: {character.get('gender', 'unknown')}" + (f"; {about}" if about else "")



# A comic's translation much longer than its source is said again shorter.
LONGER = 1.15
# A comic this share of whose letters are capitals is lettered in capitals.
COMIC_CAPITALS = 0.6


def _letter_count(text: str) -> int:
    return sum(c.isalnum() for c in text)


def _upper_share(text: str) -> float:
    letters = [c for c in text if c.isalpha()]
    return sum(c.isupper() for c in letters) / len(letters) if letters else 0.0

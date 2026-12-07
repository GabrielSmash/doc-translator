"""A comic's translation (translators/comic.py, ADR 0008): its characters,
their names as the editions write them, the story's words, balloons no
longer than they hold, interjections and capitals."""

import json

from doc_translator.languages import EN_PT_BR
from doc_translator.translators.base import Unit
from doc_translator.translators.comic import ComicStory
from test_llm import FakeLLM, Lowercase


def test_a_comics_peoples_names_are_kept_and_its_common_phrases_left():
    """People's own names stay as written ("PETER PARKER"); a character's
    name is written as the editions do (the cast sheet), common words
    translated."""
    llm = FakeLLM(["Peter Parker => PERSON\nDoctor Octopus => NAME\nArtificial Arms => WORDS"])
    texts = [
        "PETER PARKER IS LATE!",
        "WHERE IS PETER PARKER?",
        "DOCTOR OCTOPUS IS STILL BREATHING!",
        "NO ONE CAN HOLD DOCTOR OCTOPUS!",
        "WE CAN'T REMOVE THOSE ARTIFICIAL ARMS!",
        "THE ARTIFICIAL ARMS ADHERE TO HIM!",
    ]
    assert ComicStory(llm).people(texts) == ["Peter Parker"]
    assert "Artificial Arms" in llm.prompts[0][0]["content"]


def test_a_comic_is_read_whole_for_its_characters_first(monkeypatch):
    """Without knowing Spider-Man is a man, the model wrote "A SUPER-HERÓI":
    the comic is read in parts for its characters and their genders, each
    part completing the list, and the list goes with every batch."""
    import doc_translator.translators.comic as comic_module

    monkeypatch.setattr(comic_module, "CAST_CHARS", 50)  # two parts
    texts = ["Spider-Man is here!", "Doctor Octopus attacks now!", "Aunt May worries about him."]
    first = {"characters": [{"name": "Spider-Man", "gender": "male", "about": "the hero"}, {"name": "Doctor Octopus", "gender": "male", "about": "the villain"}]}
    second = {"characters": [*first["characters"], {"name": "Aunt May", "gender": "female", "about": "Peter's aunt"}]}
    llm = FakeLLM([json.dumps(first), json.dumps(second), json.dumps({"translations": ["Spider-Man está aqui!", "Doctor Octopus ataca agora!", "Aunt May se preocupa com ele."]})])
    llm.cast = True
    llm.translate_units([Unit(t, kind="balloon") for t in texts])
    assert "Spider-Man: male; the hero" in llm.prompts[1][0]["content"]  # the list so far, to complete
    batch = llm.prompts[2][1]["content"]
    assert "words for each agree with their gender" in batch
    assert "- Aunt May: female; Peter's aunt" in batch and "- Spider-Man: male; the hero" in batch


def test_a_cast_cut_short_keeps_the_characters_it_gave_whole():
    """The cast's answer outgrew its tokens and was cut: the JSON did not
    parse, the whole list was lost and every balloon of Iron Man 019 was
    translated without it ("ABELHA" for Wasp). The characters it gave whole
    are kept; its fields are kept short by the answer's schema."""
    texts = ["Wasp, Jocasta... hold the fort!", "Stark is here!"]
    cut = '{"characters": [{"name": "Wasp", "local": "Vespa", "gender": "female", "aliases": [], "proper_name": true, "about": "a hero"}, {"name": "Jocasta", "local": "Joca'
    llm = FakeLLM([cut, json.dumps({"translations": ["Vespa, Jocasta... aguentem!", "Stark está aqui!"]})])
    llm.cast = True
    llm.translate_units([Unit(t, kind="balloon") for t in texts])
    batch = "\n".join(m["content"] for m in llm.prompts[1])
    assert "- Wasp (Vespa): female; a hero" in batch


def test_a_character_the_comic_does_not_name_is_left_out():
    """Reading Iron Man 019, the 8B model listed Bruce Banner and Helen Cho,
    who are not in it. A character is kept when the text writes its name
    (with the OCR's spaces) or one of its words, or another name of its;
    a name it does not write is dropped."""
    from doc_translator.translators.checks import fold
    from doc_translator.translators.comic import _written

    text = fold("JO CASTA, WATCH OUT! HOWARD, I'M CONFUSED. STARK!")
    cast = [
        {"name": "Jocasta", "aliases": []},
        {"name": "Howard Stark", "aliases": [{"written": "Mr. Stark", "local": "Sr. Stark"}]},
        {"name": "Dr. Bruce Banner", "aliases": [{"written": "Hulk", "local": "Hulk"}]},
        {"name": "Iron Man", "aliases": [{"written": "Stark", "local": "Stark"}, {"written": "Shellhead", "local": "Lata"}]},
    ]
    kept = _written(cast, text)
    assert [c["name"] for c in kept] == ["Jocasta", "Howard Stark", "Iron Man"]
    assert kept[1]["aliases"] == [] and kept[2]["aliases"] == [{"written": "Stark", "local": "Stark"}]


def test_the_characters_names_are_written_as_the_editions_do():
    """The names are written as the target language's editions write them
    (the user's decision, as the human translation does: "HOMEM-ARANHA",
    "TOCHA HUMANA"), whatever the model does in a balloon: it kept
    "SPIDER-MAN" in one, and wrote "O FOGO DO TORCEDOR" for the Human
    Torch called "TORCH" in another. The OCR's forms ("SPIDER MAN") count,
    an article before a name is left out, a short form takes the word of
    the name the fast engine gives it ("Tocha"), and people's own names
    and roles are not terms."""
    from doc_translator.translators.comic import names_written

    texts = ["Spider Man is a joke!", "The Torch spoke today!", "It's Spider-Man, Peter Parker!", "The governor asked."]
    cast = {"characters": [
        {"name": "Spider-Man", "local": "Homem-Aranha", "gender": "male", "aliases": [{"written": "Peter Parker", "local": "Peter Parker"}], "proper_name": True, "about": "the hero"},
        # Listed with its article: the texts' "Torch" is still its short form.
        {"name": "The Human Torch", "local": "O Tocha Humana", "gender": "male", "aliases": [], "proper_name": True, "about": "a hero"},
        {"name": "the Governor", "local": "o Governador", "gender": "male", "aliases": [], "proper_name": False, "about": "asks for help"},
    ]}
    answer = ["Homem-Aranha é uma piada!", "O Tocha falou hoje!", "É o Homem-Aranha, Peter Parker!", "O governador pediu."]
    llm = FakeLLM([json.dumps(cast), json.dumps({"translations": answer})])
    llm.cast = True
    llm.reference = {"The torch.": "O tocha.", "Spider-Man": "Homem-Aranha", "The Human Torch": "O Tocha Humana", **dict(zip(texts, answer))}
    result = llm.translate_units([Unit(t, kind="balloon") for t in texts])
    assert [r.text for r in result] == answer  # no retry: the names are as the editions write them
    batch = next(p for p in llm.prompts if "JSON array" in p[-1]["content"])
    glossary = "\n".join(m["content"] for m in batch)
    assert '"Spider Man" -> "Homem-Aranha"' in glossary and '"Spider-Man" -> "Homem-Aranha"' in glossary
    assert '"Torch" -> "Tocha"' in glossary
    assert '"Peter Parker": keep' in glossary
    assert '"the Governor" ->' not in glossary and '"governor" ->' not in glossary  # a role: in the sheet, not a term
    assert "- Spider-Man (Homem-Aranha): male; the hero" in glossary  # the sheet
    assert names_written(["Dr. Octopus"], ["DR.OCTOPUS!", "DR. OCTOPUS"]) == {"DR.OCTOPUS": "Dr. Octopus", "DR. OCTOPUS": "Dr. Octopus"}


def test_balloons_see_the_story_around_them():
    """A comic's balloons are short: three before them did not tell who was
    speaking. They see about two pages before, and the balloons after."""
    texts = [f"Line number {n} of the story!" for n in range(14)]
    answers = [json.dumps({"translations": [f"Linha {n} da história!" for n in range(*span)]}) for span in ((0, 10), (10, 14))]
    llm = FakeLLM(answers)
    llm.translate_units([Unit(t, kind="balloon") for t in texts])
    first, second = (prompt[1]["content"] for prompt in llm.prompts[-2:])
    assert "Text that follows" in first and "Line number 13 of" in first.split("Text that follows")[1]
    preceding = second.split("Preceding text")[1].split("Translate")[0]
    assert all(f"Line number {n} of" in preceding for n in range(10))


def test_a_names_short_form_is_kept_too():
    from doc_translator.translators.comic import short_forms

    texts = ["They sent the Human Torch!", "Later, at the end of the Torch's lecture..."]
    assert short_forms(["Human Torch", "Aunt May", "Spider-Man"], texts) == ["Torch"]
    # Only the full name in the texts: no short form.
    assert short_forms(["Human Torch"], ["They sent the Human Torch!"]) == []


def test_a_thing_the_cast_sheet_calls_a_name_is_translated():
    """The model listed "THIEVES" and "MOUSE" as characters with proper
    names: kept, "ERA SÓ UM MOUSE". Words of the language used as things,
    after "a" or plural, are no names; "CHARLIE", a word too, is one."""
    from doc_translator.translators.comic import common_nouns

    english = Lowercase({"mouse", "thief", "thieves", "charlie", "torch", "hulk"})
    texts = [
        "Relax, Charlie! It was probably just a mouse.",
        "Mouse? You've never seen a mouse like this before!",
        "Above the startled thieves...",
        "The Hulk is here!",
    ]
    names = ["Spider-Man", "Charlie", "Mouse", "Thieves", "Hulk", "Joe"]
    assert common_nouns(names, texts, english) == {"Mouse", "Thieves"}
    assert common_nouns(names, texts, None) == set()


def test_a_word_the_fast_engine_translates_is_no_name():
    """ "FELLA" of "DON'T BE SHY, FELLA!" was kept as a name; the fast engine
    writes it "cara", and keeps "Charlie"."""
    llm = FakeLLM([])
    llm._load_source_spelling = lambda: Lowercase({"fella", "charlie", "mouse"})
    llm.reference = {"Don't be shy, fella!": "Não sejas tímido, cara!", "Relax, Charlie!": "Relaxa, Charlie!"}
    texts = ["Don't be shy, fella!", "Relax, Charlie!", "It was just a mouse."]
    assert ComicStory(llm).things(["Fella", "Charlie", "the Mouse", "Spider-Man"], texts) == {"Fella", "the Mouse"}


def test_interjections_are_lettered_as_the_target_languages_comics_do():
    """Left as written by the model ("OOF!", "HEY!"), a balloon kept its
    English; as the human translation does, they are "UF!", "EI!"."""
    from doc_translator.translators.comic import interjected

    table = EN_PT_BR.comic_interjections
    assert interjected("OOF! IT TAKES ALL MY STRENGTH!", "OOF! LEVA TODA A MINHA FORÇA!", table) == "UF! LEVA TODA A MINHA FORÇA!"
    assert interjected("HEY! WHA--?", "HEY! WHA--?", table) == "EI! QUÊ--?"
    assert interjected("Ow!", "Ow!", table) == "Ai!"
    assert interjected("ow!", "Oh!", table) == "ai!"  # interjections only: from the table
    # Only the source's: "OW" of another word, or not in the source, stays.
    assert interjected("HOW?", "HOW?", table) == "HOW?"
    assert interjected("LOOK!", "UH, OLHA!", table) == "UH, OLHA!"


def test_the_storys_own_words_are_written_alike_in_every_balloon():
    """The model wrote Doctor Octopus' arms "BRAÇOS" and "MÃOS", and left
    "WEB" in English: the words of the story the cast sheet lists, used
    more than once, are glossary terms."""
    texts = ["My web! He snapped it!", "Even your web isn't quick enough!", "His mechanical arms obey!", "Look at the sky!"]
    cast = {
        "characters": [{"name": "Spider-Man", "local": "Homem-Aranha", "gender": "male", "aliases": [], "proper_name": True, "about": "the hero"}],
        "terms": [{"written": "web", "local": "teia"}, {"written": "mechanical arms", "local": "tentáculos mecânicos"}, {"written": "sky", "local": "sky"}],
    }
    answer = ["Minha teia! Ele a partiu!", "Nem sua teia é rápida o bastante!", "Seus braços obedecem!", "Olhe o céu!"]
    llm = FakeLLM([json.dumps(cast), json.dumps({"translations": answer})])
    llm.cast = True
    llm.reference = {"Spider-Man": "Homem-Aranha", "web": "teia", "mechanical arms": "tentáculos mecânicos", **dict(zip(texts, answer))}
    assert [r.text for r in llm.translate_units([Unit(t, kind="balloon") for t in texts])] == answer
    batch = "\n".join(m["content"] for m in next(p for p in llm.prompts if "JSON array" in p[-1]["content"]))
    assert '"web" -> "teia"' in batch
    assert "mechanical arms\" ->" not in batch  # used once
    assert '"sky"' not in batch  # not translated: no term


def test_a_translation_much_longer_than_the_balloon_is_said_again_shorter():
    """The model's translations were longer than the English (1.10 of its
    letters; the human translation's 0.92), lettered small."""
    source = "Watch! You'll see in a minute!"
    long = "Observe com atenção! Você verá tudo isso em apenas um minuto!"
    llm = FakeLLM([json.dumps({"translations": [long]}), "Você já vai ver!"])
    llm.reference = {source: "Você já vai ver!"}
    assert llm.translate_units([Unit(source, kind="balloon")])[0].text == "Você já vai ver!"
    asked = llm.prompts[-1][0]["content"]
    assert f"at most {len(source)} characters" in asked
    # Asked to "say the same", the model rewrote "YOU'VE BARELY RECOVERED"
    # as "MAL SAÍ" (I): it is asked to cut words, keeping who speaks.
    assert "dropping only words" in asked and "the same person in every verb" in asked


def test_a_comic_in_capitals_is_lettered_in_capitals():
    """ "GOT You!" (the OCR's "You") was written "Você me tem!"."""
    # (Its "GOT" among small letters looks like an abbreviation: retried.)
    llm = FakeLLM([json.dumps({"translations": ["Peguei você!"]}), "Peguei você!", "Peguei você!"])
    llm.reference = {"GOT You!": "Peguei você!"}
    assert llm.translate_units([Unit("GOT You!", kind="balloon")])[0].text == "PEGUEI VOCÊ!"


def test_a_name_the_model_and_the_fast_engine_write_apart_is_chosen_by_the_model():
    """Alone, the model invented "HOMEM-AR-ANJO", and the fast engine wrote
    "Dr. Polvo": where they agree the name is taken, where they differ the
    model chooses among both and the name as written."""
    llm = FakeLLM([json.dumps({"name": "Homem-Aranha"})])
    llm.reference = {"Spider-Man": "Homem-Aranha", "Human Torch": "Tocha Humana"}
    names = ComicStory(llm).confirmed_names({"Spider-Man": "Homem-Ar-Anjo", "Human Torch": "Tocha Humana"}, {"Spider-Man": "the hero"})
    assert names == {"Spider-Man": "Homem-Aranha", "Human Torch": "Tocha Humana"}
    assert len(llm.prompts) == 1  # one choice: the torch's names agree
    asked = llm.prompts[0][0]["content"]
    assert '"Homem-Ar-Anjo"; "Homem-Aranha"; "Spider-Man"' in asked and "(the hero)" in asked


def test_a_name_holding_another_is_written_with_its_translation():
    """Chosen one by one, the model took "Tocha" for "Torch" and
    "Homem-Fogo" for "The Human Torch": one hero by two names. The fast
    engine's two agree, and are taken for both."""
    llm = FakeLLM([json.dumps({"name": "Tocha"}), json.dumps({"name": "Homem-Fogo"})])
    llm.reference = {"Torch": "Tocha", "The Human Torch": "A Tocha Humana"}
    names = ComicStory(llm).confirmed_names({"Torch": "Fogo", "The Human Torch": "Homem-Fogo"}, {})
    assert names == {"Torch": "Tocha", "The Human Torch": "A Tocha Humana"}
    # The short one kept as written ("Torch"), the long one translated.
    llm = FakeLLM([json.dumps({"name": "Torch"}), json.dumps({"name": "A Tocha Humana"})])
    llm.reference = {"Torch": "Tocha", "The Human Torch": "A Tocha Humana"}
    names = ComicStory(llm).confirmed_names({"Torch": "Torch", "The Human Torch": "O Fogo Humano"}, {})
    assert names == {"Torch": "Tocha", "The Human Torch": "A Tocha Humana"}


def test_the_storys_words_are_confirmed_by_the_fast_engine():
    """Reading the cast, the model wrote "WEB" "ARANHA": a word of the
    story the fast engine writes otherwise is chosen again by the model."""
    llm = FakeLLM([json.dumps({"name": "teia"})])
    llm.reference = {"web": "teia", "radiation": "radiação"}
    assert ComicStory(llm).confirmed_names({"web": "aranha", "radiation": "radiação"}, {}, words=True) == {"web": "teia", "radiation": "radiação"}
    assert "how is the word \"web\" translated" in llm.prompts[0][0]["content"]


def test_print_in_a_comic_in_capitals_keeps_its_case():
    """A comic lettered in capitals has its translations in capitals; its
    print (a recap page's prose, in both cases) keeps the translation's."""
    story = ComicStory(FakeLLM([]))
    story.capitals = True
    assert story.finish("SURRENDER.", "Renda-se.") == "RENDA-SE."
    recap = "Tony's living his worst nightmare: he's convinced he's merely a simulation."
    assert story.finish(recap, "Tony vive seu pior pesadelo.") == "Tony vive seu pior pesadelo."

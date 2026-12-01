"""Numbers, value signs and model tokens: found and repaired the same way
for every engine (cases from the Evertz 7700FC manual); a translation's
problems (left untranslated, an odd length, a compound in part) and its
meaning against the fast engine's."""

from doc_translator.translators.checks import (
    missing_tokens,
    plausible,
    repair_tokens,
    token_problems,
)


def test_an_altered_number_is_put_back():
    source = "Trap #1: 192.168.1.76 Trap #2: 192.168.8.140"
    translation = "Destino #1: 192.168.1.76 Destino #2: 190.168.8.140"
    assert token_problems(source, translation)
    repaired = repair_tokens(source, translation)
    assert repaired == "Destino #1: 192.168.1.76 Destino #2: 192.168.8.140"
    assert token_problems(source, repaired) == []


def test_a_stray_number_glued_to_another_is_removed():
    source = "a subnet mask configured as 255.255.255.0, this parameter"
    translation = "uma máscara configurada como 25-255.255.255.0, este parâmetro"
    assert repair_tokens(source, translation) == "uma máscara configurada como 255.255.255.0, este parâmetro"


def test_model_tokens_are_removed_and_lost_signs_written_again():
    source = "requires 100Ω STP cabling"
    translation = "requer cabos 100<tool_call> STP"
    assert token_problems(source, translation) == ["symbols lost: Ω", "model tokens: <tool_call>"]
    assert repair_tokens(source, translation) == "requer cabos 100Ω STP"


def test_reordered_and_reformatted_numbers_are_left_alone():
    # Translations reorder dates and use the decimal comma.
    assert token_problems("Sep 27, 2000", "27 de setembro de 2000") == []
    assert token_problems("Use a 2.5 mm screwdriver.", "Use uma chave de 2,5 mm.") == []
    assert repair_tokens("from page 3 to 5", "da página 5 à 3") == "da página 5 à 3"
    # A number the translation spells out is reported, not removed.
    assert repair_tokens("the two criteria", "os 2 critérios") == "os 2 critérios"


def test_the_pipeline_repairs_what_the_engine_left_wrong():
    import pymupdf

    from doc_translator.modes.document import translate_document
    from doc_translator.translators.base import UnitTranslation

    class Garbles:
        def translate_units(self, units):
            return [UnitTranslation(u.text.replace("192.168", "190.168"), list(u.segments)) for u in units]

    doc = pymupdf.open()
    doc.new_page().insert_text((72, 72), "Set the gateway to 192.168.8.1 now.", fontsize=11)
    result = translate_document(pymupdf.open("pdf", doc.tobytes()), Garbles())
    assert "192.168.8.1" in result.translations[0].text
    assert result.warnings == []


def test_a_number_split_by_a_hyphen_is_joined_back():
    source = "AT&T 258A or EIA/TIA 258B colour coding shown"
    translation = "codificação de cores AT&T 258A ou EIA/TIA 25-8B mostrada"
    assert repair_tokens(source, translation) == "codificação de cores AT&T 258A ou EIA/TIA 258B mostrada"
    # A range of the source stays a range.
    assert repair_tokens("pins 10-20", "pinos 10-20") == "pinos 10-20"


def test_vulgar_fractions_are_numbers():
    assert token_problems("When both LEDs ½ are enabled", "Quando ambos os LEDs 1/2 estão ativos") == []


def test_a_changed_code_is_a_problem():
    # A letter changed in a code is as wrong as a changed digit.
    assert token_problems("Use the RJ45 jack.", "Use o conector RG45.") == ["codes changed: RJ45"]
    assert token_problems("Image fc_release-2-19-b1 or later", "Imagem fc_release-2-19-b1 ou posterior") == []


def test_spacing_of_a_code_may_change():
    # pt-BR spaces units; the document writes "RJ-45" and "RJ45".
    assert token_problems("a 3V battery, 2.5mm wide", "uma bateria de 3 V, 2,5 mm de largura") == []
    assert token_problems("the RJ45 jack", "o conector RJ-45") == []
    assert token_problems("the 1st slot", "o 1º slot") == []
    assert token_problems("wait up to10 minutes", "aguarde até 10 minutos") == []


def test_missing_tokens_name_the_code_not_its_digits():
    source = "Table 1: Standard RJ45 Wiring Colour Codes"
    assert missing_tokens(source, "Tabela 1: Códigos de cores de fiação padrão") == ["RJ45"]
    assert missing_tokens("pins 2 and 3", "pino 2") == ["3"]


def test_the_ohm_sign_is_the_greek_omega():
    # The manual writes U+2126; a translation writes U+03A9 or loses it.
    source = "10Base-T (10 Mbps) or 100Base-TX (100 Mbps), and 568 100Ω STP cable"
    assert token_problems("568 100Ω STP cable", "cabo STP 568 de 100Ω") == []
    translation = "10Base-T (10 Mbps) ou 100Base-TX (100 Mbps), e cabos STP 568 de 100ósito"
    assert token_problems(source, translation) == ["symbols lost: Ω"]
    assert repair_tokens(source, translation) == (
        "10Base-T (10 Mbps) ou 100Base-TX (100 Mbps), e cabos STP 568 de 100Ω"
    )


def test_a_short_text_returned_as_written_is_left_in_english():
    from doc_translator.translators.base import Glossary, Unit
    from doc_translator.translators.checks import (
        leading_source_word,
        unchanged_words,
        vocabulary,
    )

    kept = Glossary(keep=["IP Address"]).pattern()
    assert unchanged_words("Voltage:", "Voltage:", kept) == ["Voltage"]
    assert unchanged_words("9 pin D Female", "9 pin D Female", kept) == ["pin", "Female"]
    # Kept terms, codes, abbreviations and dates are written as they are.
    assert unchanged_words("IP Address", "IP Address", kept) == []
    assert unchanged_words("RJ-45 GND", "RJ-45 GND", kept) == []
    assert unchanged_words("Aug 01", "Aug 01", kept) == []
    assert unchanged_words("Voltage:", "Tensão:", kept) == []
    # Names are words the document never writes in lowercase in its running
    # text; a text that is a name its screens show is that name.
    units = [
        Unit("Check the voltage of the female pin before you start.", names=["Gateway"]),
        Unit("Google Brain, Vaswani"),
        Unit("The address of the gateway is set by the network administrator."),
    ]
    known = vocabulary(units)
    assert unchanged_words("Google Brain", "Google Brain", kept, known) == []
    assert unchanged_words("Voltage:", "Voltage:", kept, known) == ["Voltage"]
    assert unchanged_words("Gateway", "Gateway", kept, known) == []
    assert unchanged_words("PE(pos,2i) = sin(pos)", "PE(pos,2i) = sin(pos)", kept) == []
    # Words the language's dictionary has in lowercase are words, though the
    # document only writes them capitalized in a table; a name among them
    # makes the text a name.
    english = Words({"blue", "brain", "cable"})
    known = vocabulary([*units, Unit("Blue"), Unit("Ribbon Cable")], english)
    assert unchanged_words("Blue", "Blue", kept, known) == ["Blue"]
    assert unchanged_words("Google Brain", "Google Brain", kept, known) == []
    assert unchanged_words("Ribbon Cable", "Ribbon Cable", kept, known) == []
    # Words the target language has too are not left untranslated.
    known = vocabulary([Unit("64 MB Flash"), Unit("Blue")], Words({"flash", "blue"}), Words({"flash"}))
    assert unchanged_words("64 MB Flash", "64 MB Flash", kept, known) == []
    assert unchanged_words("Blue", "Blue", kept, known) == ["Blue"]

    assert leading_source_word("The Frame MIB allows the user", "The Frame MIB permite que o usuário", kept) == "The"
    assert leading_source_word("Press W if you made an error", "Pressione W se você errou", kept) == ""
    assert leading_source_word("IP Address of the card is set", "IP Address da placa é definido", kept) == ""


def test_month_abbreviations_of_dates_are_written_in_the_target_language():
    from doc_translator.languages import EN_PT_BR

    assert EN_PT_BR.localize_dates("Aug 01", "Aug 01") == "Ago 01"
    assert EN_PT_BR.localize_dates("SEP 04", "SEP 04") == "SET 04"
    assert EN_PT_BR.localize_dates("Revised Dec. 2004", "Revisado em Dec. 2004") == "Revisado em Dez. 2004"
    # Not a date: "May" as a word, and months the model already translated.
    assert EN_PT_BR.localize_dates("You May 2 times", "Você pode 2 vezes") == "Você pode 2 vezes"


def test_words_the_language_does_not_have_are_found():
    from doc_translator.spelling import Spelling

    class Words:
        def lookup(self, word):
            return word in {"Remova", "os", "da", "placa", "LED", "MONITORADAS"}

    spelling = Spelling(Words())
    assert spelling.unknown("Remove the jumpers", "Remova os RETIFOS da placa") == ["RETIFOS"]
    # Words taken from the source or the document, and short abbreviations.
    assert spelling.unknown("Remove the jumper", "Remova os jumpers da placa LED") == []
    assert spelling.unknown("x", "broadcast", frozenset({"broadcast"})) == []
    # Capitals do not hide a word: looked up in lowercase too.
    assert spelling.unknown("x", "MONITORADAS", frozenset()) == []


class Words:
    """A source-language dictionary that has only the words given."""

    def __init__(self, words):
        self.words = words

    def has(self, word):
        return word in self.words


def test_abbreviations_dropped_or_spelled_out_are_found():
    from doc_translator.translators.base import Unit
    from doc_translator.translators.checks import lost_abbreviations, vocabulary

    known = vocabulary([Unit("Note that the standard connector is used.")], Words({"note", "standard"}))
    assert lost_abbreviations("BNC Female", "Conector fêmea", known) == ["BNC"]
    assert lost_abbreviations("FEC", "CORREÇÃO DE ERRO", known) == ["FEC"]
    assert lost_abbreviations("BNC Female", "BNC fêmea", known) == []
    assert lost_abbreviations("Long Beach, CA, USA.", "Long Beach, CA, EUA.", known) == []
    # Words in capitals are words; codes are checked as codes.
    assert lost_abbreviations("STANDARD", "PADRÃO", known) == []
    assert lost_abbreviations("NOTE: DVB-S input", "NOTA: entrada DVB-S", known) == []


def test_note_marks_and_addresses_are_not_words():
    from doc_translator.translators.base import Unit
    from doc_translator.translators.checks import unchanged_words, vocabulary

    # "rate³" is "rate": left in English.
    units = [Unit("The bit rate of the stream is set by the operator in the menu.")]
    known = vocabulary(units)
    assert unchanged_words("Bit rate³", "Bit rate³", None, known) == ["Bit", "rate"]
    # A name in an address does not become a word.
    units = [Unit("Visit www.kokusai-denki.com.br for more information about the products.")]
    assert "denki" not in vocabulary(units).ordinary


def test_plausible_rejects_explanations_and_empty_answers():
    source = "Connect the cable to the serial port."
    assert plausible(source, "Conecte o cabo à porta serial.")
    assert not plausible(source, "")
    assert not plausible(source, "Claro! " + "Aqui está a tradução detalhada. " * 10)
    # A heading answered with the next paragraph's translation.
    assert plausible("IP Address", "Endereço IP")
    assert not plausible("IP Address", "Este controle define o endereço IP único do 7700FC dentro da rede.")


def test_changed_numbers_are_detected():
    from doc_translator.translators.checks import problems

    assert problems("Provides a RS-232 serial port.", "Fornece uma porta serial RS-232.") == ""
    assert "232" in problems("Provides a RS-232 serial port.", "Fornece uma porta serial RS-230.")
    # pt-BR decimal comma is not a changed number.
    assert problems("Use a 2.5 mm screwdriver.", "Use uma chave de fenda de 2,5 mm.") == ""


def test_untranslated_text_is_detected_but_names_are_not():
    from doc_translator.translators.checks import untranslated

    source = "Subsequently, the 7700FC should also be upgraded with the latest information."
    assert untranslated(source, source)
    assert untranslated(source, "Subsequentemente, the 7700FC should also be upgraded with the latest information.")
    assert not untranslated(source, "Em seguida, o 7700FC também deve ser atualizado com as informações recentes.")
    assert not untranslated("**** SNMP Setup ****", "**** SNMP Setup ****")
    assert not untranslated("Trap #1: 192.168.1.76 Trap #2: 192.168.8.140", "Trap #1: 192.168.1.76 Trap #2: 192.168.8.140")
    for text in ["http://www.evertz.com", "Type: put<space><<firmwarelocation>>.bin<space>app<Enter>"]:
        assert not untranslated(text, text)
    # Quoted terms kept, the rest translated.
    assert not untranslated(
        "Changed “route” to “gateway” throughout manual", "Alterado 'route' para 'gateway' em todo o manual"
    )


def test_a_compound_translated_in_part_and_a_repeated_word_are_found():
    """The cover's blurb came back "O MAIS FASCINANTE HERÓI SUPER-HERÓI…
    TEMIDO VILLAIN SUPER-HERÓI" and passed every check."""
    from doc_translator.spelling import Spelling
    from doc_translator.translators.checks import compound_parts_left, repeated_words

    class Invented:
        """Every word but the ones given."""

        def lookup(self, word):
            return word.lower() not in {"villain", "teen"}

    words = Spelling(Invented())
    source = "THE MOST EXCITING SUPER-HERO CAPTURED BY THE MOST DREADED SUPER-VILLAIN!"
    garbled = "O MAIS FASCINANTE HERÓI SUPER-HERÓI CAPTURADO PELO MAIS TEMIDO VILLAIN SUPER-HERÓI!"
    right = "O SUPER-HERÓI MAIS EMOCIONANTE CAPTURADO PELO SUPER-VILÃO MAIS TEMIDO!"
    assert compound_parts_left(source, garbled, None, words) == ["VILLAIN"]
    assert repeated_words(source, garbled) == ["herói"]
    assert compound_parts_left(source, right, None, words) == [] and repeated_words(source, right) == []
    # Names and repetitions on purpose stay.
    assert compound_parts_left("SPIDER-MAN IS HERE!", "SPIDER-MAN ESTÁ AQUI!", None, words) == []
    assert repeated_words("GO!", "VAI, VAI!") == [] and repeated_words("NO! NO!", "NÃO! NÃO!") == []

# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""The encoding of a text file that is not UTF-8.

charset-normalizer alone answers the first page of its list that looks
clean, mostly Central European Windows-1250, for a text in Windows-1252,
1254 or 1257 ("España" read as "Espańa"), and an East Asian page for an
English text with one word-processor mark in it. Synthetic texts only.
"""

from __future__ import annotations

import json
import random
import re
import unicodedata
from pathlib import Path

import pytest
from charset_normalizer import from_bytes
from charset_normalizer.constant import IANA_SUPPORTED

from unified_kg_rag.adapters.ingestion.parser import ParserFactory
from unified_kg_rag.domain.languages import code_pages
from unified_kg_rag.domain.languages.code_pages import detect_encoding
from unified_kg_rag.domain.models import Config, Document
from unified_kg_rag.shared.utils.scripts import script_named, script_of

pytestmark = pytest.mark.unit


def _in_cp1258(text: str) -> str:
    """``text`` as Windows-1258 holds it: a tone is a combining mark."""
    return re.sub(
        "([a-zA-Z])([\u0323]?)([\u0302\u0306\u031b])",
        lambda match: unicodedata.normalize("NFC", match[1] + match[3]) + match[2],
        unicodedata.normalize("NFD", text),
    )


# The same supply terms, by the Windows page of their language.
_WESTERN = {
    "Spanish": "El proveedor entregará las piezas en España en treinta días. "
    "¿Quién paga el envío? Según el contrato, la compañía del señor Núñez.",
    "Portuguese": "O fornecedor entregará as peças em São Paulo em trinta dias. "
    "As condições não podem ser alteradas sem autorização prévia.",
    "French": "Le fournisseur livre les pièces à Genève dans un délai de trente "
    "jours. L’acheteur vérifie chaque livraison et signale les dégâts.",
    "Italian": "Il fornitore consegna i pezzi a Cantù entro trenta giorni. "
    "L'acquirente verificherà ogni spedizione, perché la qualità è garantita.",
    "German": "Der Lieferant übergibt die Teile in München in dreißig Tagen. "
    "Der Käufer prüft jede Lieferung und meldet Schäden schriftlich.",
    "Dutch": "De leverancier controleert één keer per maand de voorraad. De "
    "financiële afspraken met de cliënten worden daarna gecoördineerd.",
    "Swedish": "Leverantören levererar delarna i Göteborg inom trettio dagar. "
    "Köparen anmäler skador skriftligt. Priset får inte ändras före årets slut.",
    "Danish": "Leverandøren leverer delene i Århus inden for tredive dage. "
    "Køberen anmelder skader skriftligt. Prisen må ikke ændres før årets udgang.",
    "Norwegian": "Leverandøren leverer delene i Tromsø innen tretti dager. "
    "Kjøperen må melde fra om skader. Prisen kan også endres når året er omme.",
    "Finnish": "Toimittaja luovuttaa osat Jyväskylässä kolmessakymmenessä "
    "päivässä. Ostaja tarkastaa lähetyksen. Hintaa ei voi muuttaa kesken vuotta.",
    "Icelandic": "Birgirinn afhendir hlutina á Akureyri innan þrjátíu daga. "
    "Kaupandinn skoðar hverja sendingu og tilkynnir skemmdir skriflega.",
    "Catalan": "El proveïdor lliurarà les peces a Barcelona en trenta dies. El "
    "preu no canviarà fins a final d'any, segons l'acord amb la companyia.",
}
_CENTRAL = {
    "Polish": "Dostawca dostarczy części w Łodzi w ciągu trzydziestu dni. "
    "Kupujący sprawdzi każdą przesyłkę i zgłosi szkody na piśmie.",
    "Czech": "Dodavatel předá díly v Plzni do třiceti dnů. Kupující zkontroluje "
    "každou zásilku a ohlásí škody písemně.",
    "Slovak": "Dodávateľ odovzdá diely v Košiciach do tridsiatich dní. Kupujúci "
    "skontroluje každú zásielku a ohlási škody písomne.",
    "Hungarian": "A szállító harminc napon belül átadja az alkatrészeket "
    "Győrben. A vevő ellenőrzi a küldeményt. A fűtés díja külön tétel.",
    "Romanian": "Furnizorul livrează piesele la Iaşi în treizeci de zile. "
    "Cumpărătorul verifică fiecare transport şi anunţă în scris pagubele.",
    "Croatian": "Dobavljač isporučuje dijelove u Šibeniku u trideset dana. "
    "Kupac provjerava svaku pošiljku i prijavljuje štetu, kako je već rečeno.",
    "Slovene": "Dobavitelj preda dele v Škofji Loki v tridesetih dneh. Kupec "
    "preveri vsako pošiljko. Če se družbi dogovorita, se cena spremeni.",
}
_TEXTS = {
    "cp1252": _WESTERN,
    "cp1250": _CENTRAL,
    "cp1254": {
        "Turkish": "Tedarikçi parçaları İzmir'de otuz gün içinde teslim eder. "
        "Alıcı her sevkiyatı kontrol eder ve hasarı yazılı olarak bildirir."
    },
    "cp1257": {
        "Estonian": "Tarnija annab osad Võrus üle kolmekümne päeva jooksul. "
        "Ostja teatab kahjudest. Hind ei või aasta lõpuni muutuda.",
        "Latvian": "Piegādātājs nodod detaļas Liepājā trīsdesmit dienu laikā. "
        "Pircējs pārbauda katru sūtījumu un paziņo par bojājumiem.",
        "Lithuanian": "Tiekėjas pristato dalis į Šiaulius per trisdešimt dienų. "
        "Pirkėjas patikrina kiekvieną siuntą ir raštu praneša apie žalą.",
    },
    "cp1258": {
        "Vietnamese": _in_cp1258(
            "Nhà cung cấp giao các bộ phận tại Đà Nẵng trong vòng ba mươi ngày. "
            "Bên mua kiểm tra từng lô hàng và báo thiệt hại bằng văn bản."
        )
    },
    # The other scripts.
    "cp1251": {
        "Russian": "Поставщик передаёт детали в Твери в течение тридцати дней. "
        "Покупатель проверяет каждую партию."
    },
    "cp1253": {
        "Greek": "Ο προμηθευτής παραδίδει τα εξαρτήματα στην Πάτρα σε τριάντα "
        "ημέρες. Ο αγοραστής ελέγχει κάθε αποστολή."
    },
    "cp949": {
        "Korean": "공급자는 부산에서 삼십 일 안에 부품을 납품한다. 구매자는 모든 "
        "선적을 검사한다."
    },
    "cp932": {
        "Japanese": "供給者は三十日以内に大阪で部品を引き渡す。購入者はすべての"
        "出荷を検査し、損害を書面で通知する。"
    },
    "gb18030": {
        "Chinese": "供应商应在三十天内在杭州交付零件。买方检查每批货物，并以书面形式"
        "通知损坏情况。"
    },
    "big5": {
        "Traditional Chinese": "供應商應於三十天內在高雄交付零件。買方檢查每批貨物，"
        "並以書面通知損壞情況。"
    },
}
_BY_LANGUAGE = [
    pytest.param(page, text, id=language)
    for page, texts in _TEXTS.items()
    for language, text in texts.items()
]
# Written in ISO-8859-3, which no Windows page replaces.
_MALTESE = (
    "Il-fornitur jikkonsenja l-partijiet f'Għawdex fi żmien tletin jum. Ix-xerrej "
    "jiċċekkja kull kunsinna u jirrapporta l-ħsara bil-miktub."
)
_ENGLISH = (
    "The supplier delivers the parts within thirty days of the order. The buyer "
    "checks each shipment and reports damage in writing. The price is fixed until "
    "the end of the year, and either side can end the agreement with notice. "
)


def _write_record(path: Path, text: str, encoding: str) -> Path:
    """A pre-parsed ``Document`` file of ``text`` in ``encoding``."""
    record = {
        "document_id": "terms",
        "file_name": "terms.txt",
        "file_path": "terms.txt",
        "page_content": text,
    }
    path.write_bytes(json.dumps(record, ensure_ascii=False).encode(encoding))
    return path


def _read(data: bytes) -> str | None:
    with pytest.raises(UnicodeDecodeError):
        data.decode("utf-8")
    encoding = detect_encoding(data)
    return None if encoding is None else data.decode(encoding)


@pytest.mark.parametrize("page, text", _BY_LANGUAGE)
def test_a_text_is_read_in_the_page_of_its_language(page: str, text: str) -> None:
    assert _read(text.encode(page)) == text


@pytest.mark.parametrize("page, text", _BY_LANGUAGE)
def test_the_parser_and_the_pre_parsed_reader_agree(
    page: str, text: str, tmp_path: Path
) -> None:
    source = tmp_path / "terms.txt"
    source.write_bytes(text.encode(page))
    parsed = ParserFactory.create_parser(source, Config()).parse_file(source)
    # The parser composes the letters Windows-1258 writes with their tone.
    assert parsed.page_content == unicodedata.normalize("NFC", text)
    record = _write_record(tmp_path / "terms.json", text, page)
    assert Document.from_json_file(record).page_content == text


@pytest.mark.parametrize(
    "page, text",
    [
        # DOS and Mac exports of the same terms.
        ("cp850", _WESTERN["Spanish"]),
        ("cp850", _WESTERN["German"]),
        ("cp852", _CENTRAL["Polish"]),
        ("cp857", _TEXTS["cp1254"]["Turkish"]),
        ("mac_roman", _WESTERN["Portuguese"]),
        ("mac_latin2", _CENTRAL["Czech"]),
        ("iso8859_2", _CENTRAL["Polish"]),
        ("iso8859_13", _TEXTS["cp1257"]["Lithuanian"]),
        # Pages few texts are in, which charset-normalizer finds.
        ("iso8859_3", _MALTESE),
        ("iso8859_16", _CENTRAL["Polish"]),
        ("hp_roman8", _WESTERN["Danish"]),
        # Short ones: another page reads their letters too, but as capitals
        # within a word ("quiŽn"), or as the letters of another language than
        # the one charset-normalizer hears.
        ("mac_roman", "¿Quién paga el envío?"),
        ("mac_latin2", "Dostawca dostarczy części w Łodzi w ciągu trzydziestu dni."),
        ("cp857", "Tedarikçi parçaları İzmir'de otuz gün içinde teslim eder."),
    ],
)
def test_the_older_pages_are_read_too(page: str, text: str) -> None:
    assert _read(text.encode(page)) == text


@pytest.mark.parametrize(
    "page, text",
    [
        ("cp857", _TEXTS["cp1254"]["Turkish"]),
        ("cp775", _TEXTS["cp1257"]["Lithuanian"]),
    ],
)
def test_the_frame_of_a_dos_text_is_no_word(page: str, text: str) -> None:
    # The lines and blocks are letters in a Mac page.
    line, sides = "═" * 40, text.replace(". ", ". ║\n║ ")
    framed = f"╔{line}╗\n║ {sides} ║\n╚{line}╝\n█▀▀ ░░▒▒▓▓\n"
    assert _read(framed.encode(page)) == framed


@pytest.mark.parametrize(
    "page, text",
    [
        # The letters of one script are those of the other at the same bytes,
        # but for the Greek ones with an accent: this was read as Cyrillic.
        (
            "cp1253",
            "Ο προμηθευτής παραδίδει τα εξαρτήματα στην Πάτρα σε τριάντα ημέρες. "
            "Η εγγύηση ισχύει για δύο χρόνια. Οι ζημιές δηλώνονται γραπτώς.",
        ),
        # A small text without a capital is written in several of the pages:
        # the frequencies of its letters tell.
        ("cp1251", "цена остаётся неизменной до конца года"),
        ("koi8_r", "срок поставки тридцать дней со дня заказа"),
        ("mac_cyrillic", "цена остаётся неизменной до конца года"),
        ("mac_cyrillic", "Гарантия действует два года."),
        # The menu of a web page, its words run together by the extraction:
        # a capital within a word is a small letter in the Greek Mac page.
        (
            "cp1251",
            "Главная страница О компании Каталог товаров ДатчикиДавления "
            "ФильтрыОсушители РелеТемпературы Доставка и оплата Гарантия Контакты",
        ),
    ],
)
def test_greek_and_cyrillic_are_told_apart(page: str, text: str) -> None:
    assert _read(text.encode(page)) == text


@pytest.mark.parametrize(
    "page, text",
    [
        ("cp950", "供應商於 9:00～17:00 在高雄交付零件。"),
        ("cp950", "供應商代表為約翰‧史密斯，零件於三十天內在高雄交付。"),
        # By the name its head declares, as browsers read it.
        ("cp932", '<meta charset="shift_jis"><p>9時～17時</p>'),
    ],
)
def test_a_two_byte_text_keeps_the_signs_of_its_windows_page(
    page: str, text: str
) -> None:
    # "～" is "∼" and "‧" is "•" in Big5, "～" is "〜" in Shift JIS.
    assert _read(text.encode(page)) == text


def test_a_word_in_no_alphabet_does_not_keep_another_page() -> None:
    text = _WESTERN["Norwegian"] + " Ref. ÆÑ-7."
    assert _read(text.encode("cp1252")) == text


@pytest.mark.parametrize(
    "page, text",
    [
        # In Windows-1252 the words end in signs that open one: "fix‚",
        # "kielt„", "pu•".
        ("cp850", "Le prix est fixé et le lot est livré."),
        ("cp850", "Ostaja maksaa kahta kieltä."),
        ("cp850", "Il prezzo può cambiare, però resta basso."),
        ("cp1252", "Die Prüfung ist „neu“ und ‚alt‘."),
        ("cp1252", "•first item\n•second item\n"),
    ],
)
def test_a_sign_that_opens_a_word_does_not_end_one(page: str, text: str) -> None:
    assert _read(text.encode(page)) == text


@pytest.mark.parametrize(
    "page, text",
    [
        # "öö" is two letters of another script in a DOS page ("÷÷" in cp775),
        ("cp1257", "Müüja teeb töö ära. Ostja maksab hinna."),
        # and "éé" one in Big5 ("澭n").
        ("cp1252", "De koper betaalt één keer per maand."),
    ],
)
def test_a_doubled_letter_is_no_word_of_another_script(page: str, text: str) -> None:
    assert _read(text.encode(page)) == text


@pytest.mark.parametrize(
    "page, text",
    [
        # Read as rare syllables of cp949,
        (
            "cp932",
            "等級別、工場別の不良品数\n工場,１級,２級,３級\n大阪,１２,３,０\n",
        ),
        # and found to be no text.
        ("cp949", "# 부품 공급 조건\n\n| 항목 | 값 |\n|---|---|\n| `납기` | 30일 |\n"),
        # Their bytes are characters of the other sets too.
        ("euc_jp", "部品名：軸受　数量：１２０個　ポンプ（Ａ型）"),
        ("gb18030", "《供应合同》　【尺寸】　数量：１２０件　型号：Ａ１"),
    ],
)
def test_an_east_asian_text_of_signs_and_digits_is_read(page: str, text: str) -> None:
    assert _read(text.encode(page)) == text


@pytest.mark.timeout(20)
def test_a_long_run_of_letters_takes_linear_time() -> None:
    # A sequence of bases on one line: these 100k letters take a minute when
    # the start of a word is looked for at each of them.
    text = "La señal:\n" + "ACGT" * 25_000 + "\n"
    assert _read(text.encode("cp1252")) == text


def test_a_long_list_of_names_is_read_from_its_first_ones() -> None:
    # Each different word is read in every page: 60,000 took 15 seconds.
    names = [f"{a}{b}ñ{c}" for a in "BCDFGHJK" for b in "aeiou" for c in "aeiou"]
    text = "\n".join(
        f"{name}{end}" for name in names for end in map(chr, range(97, 123))
    )
    assert _read(text.encode("cp1252")) == text
    assert len(code_pages._words(text.encode("cp1252"))) == code_pages._MOST_WORDS


@pytest.mark.parametrize(
    "page, text",
    [
        ("cp1252", "Attendees: Müller, Núñez, François, Søren, João and Björn."),
        ("cp1252", "Offices: Zürich, São Paulo, Málaga, Malmö and Tromsø."),
        ("cp1252", _WESTERN["German"] + " Die Teile kommen von Škoda."),
        ("cp1250", "Attendees: Dvořák, Łukasz, Győző, Timişoara and Košice."),
        (
            "cp1254",
            _TEXTS["cp1254"]["Turkish"] + " José Núñez, François Müller, Søren Kjær.",
        ),
        (
            "cp1257",
            _TEXTS["cp1257"]["Lithuanian"] + " Müller, Björn, Łukasz, Søren.",
        ),
    ],
)
def test_names_from_other_languages_keep_the_page(page: str, text: str) -> None:
    # No one language has all of these letters.
    assert _read(text.encode(page)) == text


@pytest.mark.parametrize(
    "mark",
    [
        "10\u00a0km",
        "it’s",
        "the “fixed” price",
        "€10",
        "£1.5m",
        "§ 5",
        "35°",
        "5 m²",
        "Acme™",
        "café",
        "Zürich",
        "El Niño",
        "São Paulo",
        "Malmö",
        "35°C",
        "10 µm",
    ],
)
@pytest.mark.parametrize("repeat", [1, 12])
def test_one_mark_or_name_makes_no_other_language_of_an_english_text(
    mark: str, repeat: int
) -> None:
    # The non-breaking space of "10 km" and the apostrophe of "it’s" took the
    # letter after them into a letter of an East Asian page; one "é" was "é"
    # in Windows-1250 too, but "ñ" and "ã" were "ń" and "ă".
    text = _ENGLISH + mark + " " + _ENGLISH * repeat
    assert _read(text.encode("cp1252")) == text


@pytest.mark.parametrize(
    "text",
    [
        "Keep at 35°C.",
        "Gap: 10 µm, 35 °C",
        "id,temp\n1,35°C\n2,20°C\n",
        # Signs alone: every page has them, and a Windows page is the likely one.
        "“Quoted” text – with ‘signs’ only…",
        "¥5 £3",
    ],
)
def test_a_small_file_with_signs_alone_is_in_windows_1252(text: str) -> None:
    # "°C" is one letter in Big5 ("蚓").
    assert _read(text.encode("cp1252")) == text


@pytest.mark.parametrize(
    "page, text",
    [
        ("cp949", "id,name\n1,김\n2,이\n3,박\n4,최\n"),
        ("cp949", "date,qty\n2024년5월6일,3\n2024년6월1일,5\n"),
        ("cp932", "id,sex\n1,男\n2,女\n"),
        ("cp932", "1号 2号 3号"),
        ("cp932", "id,name\n1,ﾔﾏﾀﾞ ﾀﾛｳ\n2,ｽｽﾞｷ ﾊﾅｺ\n"),
        ("cp932", "ｱｲｳ"),
        # An East Asian page holds the marks of an English text as its own.
        ("cp932", "id,value\n1,it’s\n2,the “large” one\n"),
        ("big5", "See 表 1 and 表 2."),
        ("big5", "Order A4紙張B5 today."),
        # An ASCII letter is the second half of some of these, as it is of an
        # apostrophe and the letter after it.
        ("big5", "id,size\n1,A大\n2,B中\n3,C小\n"),
        ("cp932", "id,part\n1,Aア\n2,Bイ\n3,Cウ\n"),
        ("big5", "id,value\n1,100㎡\n2,50㎡\n"),
        ("cp1251", "имя,возраст\nИван,5\n"),
        ("cp1256", "الاسم,العمر\nعلي,5\n"),
        ("cp874", "ผู้ขายส่งมอบชิ้นส่วนภายในสามสิบวัน"),
    ],
)
def test_a_small_file_of_another_script_keeps_its_page(page: str, text: str) -> None:
    assert _read(text.encode(page)) == text


def test_a_declared_encoding_is_followed() -> None:
    # "č" is "è" in Windows-1252, a letter of Italian and French: only the
    # head says which.
    body = "<p>Račun</p>"
    assert _read(body.encode("cp1250")) == "<p>Raèun</p>"
    page = f'<html><meta charset="windows-1250">{body}</html>'
    assert _read(page.encode("cp1250")) == page
    page = f'<?xml version="1.0" encoding="windows-1250"?>{body}'
    assert _read(page.encode("cp1250")) == page


def test_a_declared_encoding_that_reads_control_characters_is_not_followed() -> None:
    # Browsers read a page labelled ISO-8859-1 as Windows-1252: ISO-8859-1
    # has no "“", "’" or "€" (its bytes 0x80 to 0x9F are control characters).
    page = f'<meta charset="iso-8859-1"><p>{_ENGLISH}it’s “fixed”</p>'
    assert _read(page.encode("cp1252")) == page
    page = f'<meta charset="iso-8859-1"><p>{_WESTERN["Spanish"]}</p>'
    assert _read(page.encode("iso8859-1")) == page


@pytest.mark.parametrize("name", ["utf-8", "x-user-defined"])
def test_a_declaration_that_does_not_read_the_text_is_passed_over(name: str) -> None:
    # A page saved again in another encoding, and a name that is none.
    page = f'<meta charset="{name}"><p>{_WESTERN["Norwegian"]}</p>'
    assert _read(page.encode("cp1252")) == page


@pytest.mark.parametrize(
    "encoding, text",
    [
        ("utf-16", _WESTERN["German"]),
        ("cp037", _WESTERN["German"]),
        # Their bytes are letters of words in a Latin page too.
        ("cp037", "seven orders"),
        ("cp037", "open order"),
    ],
)
def test_an_encoding_without_ascii_bytes_is_left_to_the_detector(
    encoding: str, text: str
) -> None:
    data = text.encode(encoding)
    best = from_bytes(data).best()
    assert best is not None
    assert detect_encoding(data) == best.encoding
    assert b"Latin".decode(best.encoding, "replace") != "Latin"


def test_binary_data_is_no_text() -> None:
    assert detect_encoding(random.Random(7).randbytes(3072)) is None


def test_a_byte_order_mark_is_no_text_of_a_pre_parsed_document(tmp_path: Path) -> None:
    text = _TEXTS["gb18030"]["Chinese"]
    for encoding in ("gb18030", "utf-16-le"):
        path = _write_record(tmp_path / "terms.json", text, encoding)
        path.write_bytes("\ufeff".encode(encoding) + path.read_bytes())
        assert Document.from_json_file(path).page_content == text


def test_every_latin_page_of_the_detector_is_listed() -> None:
    # A text in a page that is not is read in another one. A release of
    # charset-normalizer may read more pages.
    def is_latin(encoding: str) -> bool:
        if b"Latin".decode(encoding, "replace") != "Latin":
            return False
        letters = [
            char
            for byte in range(0x80, 0x100)
            for char in bytes([byte]).decode(encoding, "ignore")
            if char.isalpha()
        ]
        latin = sum(script_of(char) is script_named("latin") for char in letters)
        return latin > len(letters) / 2

    other_scripts = (code_pages._GREEK, code_pages._CYRILLIC)
    assert {page for page in IANA_SUPPORTED if is_latin(page)} == {
        page
        for page, languages in code_pages._PAGES.items()
        if languages not in other_scripts
    }


def test_each_alphabet_can_be_written_in_its_page() -> None:
    # A mistyped letter would never match.
    pages = {
        language: page
        for page, languages in code_pages._WINDOWS_PAGES.items()
        for language in languages
    } | {"Esperanto": "iso8859_3", "Maltese": "iso8859_3", "Welsh": "iso8859_14"}
    pages |= {"Greek": "cp1253"} | dict.fromkeys(code_pages._CYRILLIC, "cp1251")
    alphabets = {
        language: letters
        for languages in code_pages._PAGES.values()
        for language, letters in languages.items()
    }
    assert pages.keys() == alphabets.keys()
    for language, letters in alphabets.items():
        assert all(letter == letter.lower() for letter in letters), language
        # "ΐ" has no capital of its own.
        capitals = [upper for char in letters if len(upper := char.upper()) == 1]
        text = "".join(sorted(letters) + sorted(capitals))
        # Windows-1258 has no letter with a tone, every other page no accent
        # apart from its letter ("İ" in lower case is an "i" and a dot).
        page = pages[language]
        text = unicodedata.normalize("NFC", text).replace("i\u0307", "")
        assert (_in_cp1258(text) if page == "cp1258" else text).encode(page), language

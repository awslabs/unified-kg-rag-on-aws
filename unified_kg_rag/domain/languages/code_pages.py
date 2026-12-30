# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Which encoding a text that is not UTF-8 was written in.

charset-normalizer ranks the encodings that decode a text by how clean a few
samples of it look and how near its letters come to a language's
frequencies. That tells the script, and the language of a longer text. It
does not tell the code pages of the Latin script apart: 0xF1 is "ñ" in
Windows-1252 and "ń" in Windows-1250, either looks clean, and the first page
of its list is its answer ("Espańa"). Nor does it always tell Greek from
Cyrillic, whose letters are the same bytes. Alphabets tell them apart, so the
page of a Latin, Greek or Cyrillic text is chosen here: the one in which the
words of the whole text are written in the alphabet of one language, but for
the names from others.
Nor does it know a table of full-width digits and brackets for a clean text:
such an East Asian text it finds binary, or reads as the rare characters of
another page. The page is then the one in whose national character set the
text is written.
"""

import codecs
import re
import unicodedata
from collections import Counter
from collections.abc import Iterable, Iterator
from contextlib import suppress
from itertools import pairwise
from operator import itemgetter
from string import ascii_lowercase

from unified_kg_rag.shared.utils.scripts import letter_class

__all__ = ["detect_encoding"]


def _by_language(
    shared: str = ascii_lowercase, /, **letters: str
) -> dict[str, frozenset[str]]:
    """The alphabets in lower case, from the letters they share and each
    one's own ("İ" is an "i" with a dot then, two characters)."""
    return {
        language: frozenset(map(str.lower, shared + own))
        for language, own in letters.items()
    }


# The letters a language writes beyond ASCII: the main exemplar characters of
# Unicode CLDR, by the name charset-normalizer gives the language. A language
# whose letters are among another one's (Albanian: French) is left out.
_WESTERN = _by_language(
    Catalan="àçéèíïóòúü",
    Danish="æøå",
    Dutch="áäéëíïóöúü",
    Finnish="šžåäö",
    French="àâæçéèêëîïôœùûüÿ",
    German="äöüß",
    Icelandic="áðéíóúýþæö",
    Italian="àéèìòù",
    Norwegian="àéóòôæøå",
    Portuguese="àáâãçéêíóôõú",
    Spanish="áéíñóúü",
    Swedish="àéåäö",
)
_CENTRAL = _by_language(
    Croatian="čćđšž",
    Czech="áčďéěíňóřšťúůýž",
    Hungarian="áéíóöőúüű",
    Polish="ąćęłńóśźż",
    Romanian="ăâîşţ",
    Slovak="áäčďéíĺľňóôŕšťúýž",
    Slovene="čšž",
)
_TURKISH = _by_language(Turkish="çğıİöşü")
_BALTIC = _by_language(
    Estonian="šžõäöü",
    Latvian="āčēģīķļņšūž",
    Lithuanian="ąčęėįšųūž",
)
_VIETNAMESE = _by_language(
    Vietnamese="àảãáạăằẳẵắặâầẩẫấậđèẻẽéẹêềểễếệìỉĩíịòỏõóọôồổỗốộơờởỡớợùủũúụưừửữứựỳỷỹýỵ"
)
# Languages with a page of their own beside those.
_OTHERS = _by_language(
    Esperanto="ĉĝĥĵŝŭ",
    Maltese="àċèġħìòùż",
    Welsh="àáâäèéêëìíîïòóôöùúûüẁẃŵẅỳýŷÿ",
)

_GREEK = _by_language("", Greek="αάβγδεέζηήθιίϊΐκλμνξοόπρσςτυύϋΰφχψωώ")
_CYRILLIC = _by_language(
    "абвгдежзклмнопрстуфхцчш",
    Belarusian="ёійўыьэюя",
    Bulgarian="ийщъьюя",
    Macedonian="ѓѕијљњќџ",
    Russian="ёийщъыьэюя",
    Serbian="ђијљњћџ",
    Ukrainian="ґєиіїйщьюя",
)

# The pages, each with the alphabets written in it. Of those that read a text
# equally well a Windows page of the Latin script is taken, else the one
# charset-normalizer found: it knows the letters of the other scripts by their
# frequencies.
_WINDOWS_PAGES = {
    "cp1252": _WESTERN,
    "cp1250": _CENTRAL,
    "cp1254": _TURKISH,
    "cp1257": _BALTIC,
    "cp1258": _VIETNAMESE,
}
_PAGES = {
    **_WINDOWS_PAGES,
    # ISO
    "latin_1": _WESTERN,
    "iso8859_15": _WESTERN,
    "iso8859_2": _CENTRAL,
    "iso8859_9": _TURKISH,
    "iso8859_13": _BALTIC,
    # DOS
    "cp850": _WESTERN,
    "cp858": _WESTERN,
    "cp437": _WESTERN,
    "cp852": _CENTRAL,
    "cp857": _TURKISH,
    "cp775": _BALTIC,
    "cp860": _WESTERN,
    "cp861": _WESTERN,
    "cp863": _WESTERN,
    "cp865": _WESTERN,
    # Mac
    "mac_roman": _WESTERN,
    "mac_iceland": _WESTERN,
    "mac_latin2": _CENTRAL,
    "mac_turkish": _TURKISH,
    # Greek and Cyrillic (not mac_greek: it reads a Russian menu as Greek)
    "cp1253": _GREEK,
    "cp1251": _CYRILLIC,
    "iso8859_7": _GREEK,
    "iso8859_5": _CYRILLIC,
    "koi8_r": _CYRILLIC,
    "koi8_u": _CYRILLIC,
    "cp866": _CYRILLIC,
    "cp855": _CYRILLIC,
    "mac_cyrillic": _CYRILLIC,
    # Rare (below)
    "iso8859_3": _OTHERS,
    "iso8859_4": _BALTIC,
    "iso8859_10": _WESTERN | _BALTIC,
    "iso8859_14": _OTHERS,
    "iso8859_16": _CENTRAL,
    "hp_roman8": _WESTERN,
}
# The pages few texts are in. Each holds letters of several regions, so it
# reads a list of names from them as well as any: only charset-normalizer
# proposes one.
_RARE_PAGES = frozenset(
    {"iso8859_3", "iso8859_4", "iso8859_10", "iso8859_14", "iso8859_16", "hp_roman8"}
)
_ALPHABETS = {
    alphabet for languages in _PAGES.values() for alphabet in languages.values()
}

# What a text says its encoding is, in an HTML or XML head.
_DECLARATION = re.compile(rb"(?:charset|coding)[:= ]+[\"']?([\w-]+)", re.IGNORECASE)

# The signs a text of any language may hold: those of Windows-1252, and the
# letters among them that are signs. Some join two words.
_SIGNS = "ªºµ" + "".join(
    char
    for char in bytes(range(0x80, 0x100)).decode("cp1252", "ignore")
    if not char.isalpha()
)
_JOINING_SIGNS = re.compile("[‘’´–—…·\u00a0\u00ad]+")
# A low quote opens a quotation in every language and a bullet an item: at the
# end of a word, such a byte is a letter of another page ("perché" in DOS).
_ENDING_SIGNS = _SIGNS.translate(dict.fromkeys(map(ord, "‚„•")))
# The lines and blocks a DOS text is framed with.
_DRAWN = re.compile("[\u2500-\u259f]+")

# A word with bytes beyond ASCII, and how many different ones a page is told
# from: more than enough, and a bound on the time a long list of names takes.
_WORD = re.compile(rb"(?<![A-Za-z])[A-Za-z]*[\x80-\xff][A-Za-z\x80-\xff]*")
_MOST_WORDS = 2000

# A unit after a number in the Windows and ISO pages: "35°C", "10 µm".
_UNIT = re.compile(rb"[0-9] ?[\xb0\xb5\xba][A-Za-z]")

# What a word in another language's alphabet counts beside one in that of the
# text's language: a name from elsewhere tells for its page too, but less. On
# 21,000 samples of public text in 28 languages 0.7 to 0.9 read alike; at 0.5
# one text in a hundred with such names is misread.
_NAME_WEIGHT = 0.7

# The pages charset-normalizer finds that Windows extends, and reads a few
# signs in as other characters: "～" is "∼" in Big5.
_EXTENDED_PAGES = {"shift_jis": "cp932", "big5": "cp950"}
# The two-byte pages, each with the national character set it extends (JIS X
# 0208, KS X 1001, GB 2312, Big5).
_BASE_SETS = {
    "cp932": "iso2022_jp",
    "euc_jp": "iso2022_jp",
    "cp949": "iso2022_kr",
    "gb18030": "gb2312",
    "cp950": "big5",
}
# The share of its characters a text has in the set of its page, and the one
# below which a reading holds the rare additions of the wrong page. Neither
# is a fine one: on 8,920 public texts 0.7 to 0.95 and 0.3 to 0.8 read alike,
# but for nine.
_WRITTEN = 0.9
_MISREAD = 0.5

# A letter of another script than Latin: next to another one, and next to an
# ASCII letter.
_OTHER_LETTER = rf"(?=[^\W\d_])[^{letter_class('latin')}]"
_IN_OTHER_WORD = re.compile(_OTHER_LETTER * 2)
_IN_LATIN_WORD = re.compile(
    rf"(?<=[A-Za-z]){_OTHER_LETTER}|{_OTHER_LETTER}(?=[A-Za-z])"
)


def detect_encoding(data: bytes) -> str | None:
    """The encoding of ``data``, a text that is not UTF-8; ``None`` when no
    encoding reads it as text (a binary file)."""
    from charset_normalizer import from_bytes

    best = from_bytes(data).best()
    if best is None:
        return _two_byte_page(data)
    text = str(best)
    found = _EXTENDED_PAGES.get(best.encoding, best.encoding)
    if _is_declared(data, text, best.encoding):
        return found
    # A page that is not listed is another script's. It yields only to a
    # Windows page that reads every word.
    listed = best.encoding in _PAGES
    if not listed and not _may_be_latin(data, text, best.encoding):
        # A Thai text, one byte a letter, is in none of the sets.
        misread = len(text) < len(data) and all(
            _written_in(base, text) < _MISREAD for base in _BASE_SETS.values()
        )
        return (_two_byte_page(data) if misread else None) or found
    words = _words(data)
    # Among equals the first one is taken.
    ranked = dict.fromkeys((*_WINDOWS_PAGES, best.encoding, *_PAGES))
    readings = (
        ((fit, page in _WINDOWS_PAGES, language == best.language), page)
        for page in (ranked if listed else _WINDOWS_PAGES)
        if page not in _RARE_PAGES or page == best.encoding
        for language, fit, known in _fits(words, page)
        if listed or known == 1
    )
    _, page = max(readings, key=itemgetter(0), default=(None, found))
    return page


def _written_in(base: str, text: str) -> float:
    """The share of the characters of ``text`` beyond ASCII in the set
    ``base``."""
    chars = Counter(re.sub("[\0-\x7f]", "", text))
    held = (count for char, count in chars.items() if char.encode(base, "ignore"))
    return sum(held) / max(chars.total(), 1)


def _two_byte_page(data: bytes) -> str | None:
    """The two-byte page in whose set nearly all the characters it reads in
    ``data`` lie; of several, the one charset-normalizer finds most like a
    language."""
    from charset_normalizer import from_bytes

    pages = []
    for page, base in _BASE_SETS.items():
        with suppress(UnicodeDecodeError):
            if _written_in(base, data.decode(page)) >= _WRITTEN:
                pages.append(page)
    if len(pages) < 2:
        return pages[0] if pages else None
    best = from_bytes(data, cp_isolation=pages, threshold=1).best()
    return best.encoding if best else None


def _is_declared(data: bytes, text: str, encoding: str) -> bool:
    """Whether the head of ``data`` names ``encoding``, which reads it as
    ``text``. One that reads a control character is not the encoding: a page
    labelled ISO-8859-1 is often in Windows-1252, as browsers read it."""
    if re.search(r"[\x80-\x9f]", text):
        return False
    for name in _DECLARATION.findall(data[:8192]):
        try:
            if codecs.lookup(name.decode()).name == codecs.lookup(encoding).name:
                return True
        except LookupError:
            continue
    return False


def _may_be_latin(data: bytes, text: str, encoding: str) -> bool:
    """Whether ``text``, what ``encoding`` reads in ``data``, may be a Latin
    text with a few bytes beyond ASCII. Its letters of another script then
    stand alone, and in a two-byte page each took the byte after it, mostly
    an ASCII letter: "China’s" is "China𠏋" in Big5, "35°C" is "35蚓"."""
    # UTF-16 and EBCDIC hold no ASCII letter as such; every Latin page does.
    if b"Latin".decode(encoding, "replace") != "Latin" or _IN_OTHER_WORD.search(text):
        return False
    return bool(
        len(text) == len(data) or _UNIT.search(data) or _IN_LATIN_WORD.search(text)
    )


def _words(data: bytes) -> set[bytes]:
    """The different words of ``data`` with bytes beyond ASCII, the first
    ``_MOST_WORDS`` of them."""
    words: set[bytes] = set()
    for match in _WORD.finditer(data):
        words.add(match[0])
        if len(words) == _MOST_WORDS:
            break
    return words


def _fits(words: set[bytes], page: str) -> Iterator[tuple[str, float, float]]:
    """How well ``page`` reads ``words``, by each of its languages: the share
    of the words in the alphabet of the language, one in another language's
    (a name) counting less, and the share in either. Nothing when the page
    lacks one of the bytes."""
    read: Counter[frozenset[str]] = Counter()
    for word in words:
        try:
            text = word.decode(page)
        except UnicodeDecodeError:
            return
        # Windows-1258 writes the tone of a vowel after it.
        for part in _JOINING_SIGNS.split(unicodedata.normalize("NFC", text)):
            part = part.lstrip(_SIGNS).rstrip(_ENDING_SIGNS)
            read[_letters("" if _DRAWN.fullmatch(part) else part)] += 1

    def share(alphabets: Iterable[frozenset[str]]) -> float:
        fitting = (
            count
            for letters, count in read.items()
            if any(letters <= alphabet for alphabet in alphabets)
        )
        return sum(fitting) / read.total()

    known = share(_ALPHABETS)
    for language, alphabet in _PAGES[page].items():
        own = share([alphabet])
        yield language, own + _NAME_WEIGHT * (known - own), known


def _letters(word: str) -> frozenset[str]:
    """The letters of ``word`` in lower case. A capital after a small letter,
    which no word has, stays one and is in no alphabet."""
    return frozenset(
        char if before.islower() and char.isupper() else char.lower()
        for before, char in pairwise(f" {word}")
    )

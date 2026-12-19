`InputDocument.filters` takes a key in a script whose letters carry combining marks (Devanagari, Thai, Arabic with
harakat) and a key given decomposed (an accented Latin or a Kana key as macOS writes it), which it refused with a
message that printed the key looking valid: it reads a key in NFC first, as a query and a seed graph do, and takes
letters with their marks.

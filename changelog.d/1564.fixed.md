A CSV column whose header repeats another name, or is blank like another, is read as its own numbered column;
before, only the last of them was kept. Files with such columns are extracted again on the next run; an export
whose blank-named columns hold no value keeps its text.

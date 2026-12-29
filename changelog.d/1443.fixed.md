A Japanese, Korean or Chinese text file that is not UTF-8 is read when it holds many full-width digits, brackets and
table marks. Detection took such a text for a binary file, which failed to parse, or for one in another East Asian
page ("等級別、工場別" as "뱳땳빶갂뛊뤾빶"), which was indexed so without a warning: 13 of 240 CSV files of Japanese public
portals, and 16% of the passages of a set of Japanese government documents. All but two of those files, and 99.6% of
the passages, are read as written now. A Windows-1252 file with a word like the Dutch "één" is no longer read in Big5.

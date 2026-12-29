# Multilingual corpora

> 🇰🇷 한국어판: [multilingual.ko.md](./multilingual.ko.md)

A corpus in Korean or another language, or in several, needs its language
set for translation, for the search analyzers and for chunk sizes. How the
pieces work inside: [Design §8.3](../design/aws-integration.md#83-multilingual-processing).

## Translation

Set the corpus's predominant language and the target you want to index in:

```yaml
processing:
  translation:
    enabled: true
    source_language: "ko"
    target_language: "en"
    additional_target_languages: ["ja"]   # index additional languages too
```

With `source_language == target_language` and no additional targets, the
translation stage is skipped at no cost, even with `enabled: true`. With
`enabled: false` the corpus is indexed as written.

**Query translation.** A query is translated into the index language (below),
or into the language it requests with `target_language`, exactly when it is
written in another one: a Korean question on an English index is searched in
English, and an English question after a ko→en ingest costs no translator
call. The query's language is read from its script and, among Latin-script
languages, its function words. A query in words several of these languages
write ("Precio de la entrega": Spanish and French write "de" and "la") is
translated unless the index is in one of them; one without any (a name or
keywords: "Acme Corp", "GPT-4o") is searched as written, on any index.
One that quotes a name with more such words than its own ("Compare Acme with
Banco de la República") costs a translator call too, and one in a
Latin-script language without a profile (Dutch, Polish) is translated only
where it holds such words.
A question in a script no profile writes (Greek, Khmer, Georgian, Bengali:
its words tell no language) is translated when that script is not the index
language's, as its script shows it is in another language: on an English
index it is searched in English.
Han characters with no Hangul or Kana read as Chinese, except on a Japanese
index, where they read as Japanese: a kanji-only query there (`東京都人口`,
`日本国憲法第九条`) is a Japanese one. So a Chinese question written in Han
alone on a Japanese index (`这家公司有多少供应商？`) is searched as written,
not translated: the vector half still matches the Japanese text, the
lexical half finds only the characters both write alike (Simplified `东京`
does not match `東京`), and an answer with no context declines in Japanese.
Ask such an index in Japanese, or translate the question first.
On an index whose language has no profile (`sw`, `fa`: **Other languages**
under [Analyzers](#analyzers)), function words alone tell the query's
language, so a question in another script (a Korean one on a Swahili
index) is searched as written too.
The lexical (BM25) half of a translated question's search also searches the
question as asked, a document's scores for the two summed: BM25 matches
terms, so the translation alone finds nothing in text written in the
question's language (a Korean question on Korean documents indexed as
written under the default `source_language: en`), while the vector half,
which embeds the translation, matches across languages. A question searched
as written is searched as before.

**One index language.** The corpus is indexed in `target_language` when
translation runs and in `source_language` otherwise. Every component follows
it: extraction, gleaning, description summaries, community reports and the
summary tree are written in it, the text units are embedded in it, the
entity, relationship, claim and report indexes are analyzed for it, and a
query's entities and keywords, DRIFT's and iterative's follow-up queries and
global search's map points are written in it. A language a query requests
(`RAGInput.target_language`) is the query translation's only: the text units
carry a `translated_text_<language>` field per additional target, which its
lexical search reads, while the graph indexes hold the index language alone.
The answer is written in the language of the query. With `enabled: false`,
`target_language` therefore has no effect but the translated-text fields'
mapping.

**Declaring the corpus language.** Set `source_language` to the corpus
language and choose what is indexed: `enabled: false` indexes the corpus as
written (queries in another language are translated into it, but on an
index language without a profile only those its function words tell), and
`enabled: true` with another `target_language` translates every document
into the target at the next build (queries are searched in the target).
`source_language` alone leaves translation on, the default, with the target
`en`: the next build translates a Korean corpus into English. Queries read
the same settings, so query a namespace with the translation settings it was
built with; otherwise a question is translated into another language than
the indexed text, and only its words as asked match that text lexically:
text in a third language, and the entity, relationship and report indexes,
are matched through the translation. Measured on 150 Korean, Japanese and
Chinese documents each, indexed as written under the default
`source_language: en`: lexical hit@5 on questions in the documents' language
was 0.20 to 0.32 when only the translation was searched (hybrid search no
better than vector search alone), and is 1.00 with the question as asked
searched beside it, as with the language declared and `enabled: false`.
The loading stage's WARNING (below) names both settings.

**Several languages.** A namespace has one index language. Index a corpus
in several languages as one namespace per language, each built and queried
with its own `source_language` and `enabled: false`, or translate it into
one target language.

**Failures.** A text unit whose translation fails is extracted in its
source language; a failed call for a whole target language fails the stage
unless `processing.ignore_errors: true`. An incremental run records the
documents of the `failed_units` as failed, so the next run retries them.

**Stored translations.** A text unit's translations are stored by its text
under the translation settings, every language in one record, so a reset or
an edited document translates only new text. Changing
`additional_target_languages` (or the source language, the translation
model or its prompt) keys every record anew: the next build translates every
unit into every listed language again, and a unit whose target-language
translation then reads otherwise is extracted again. The records of text no
unit holds any more are deleted by the next full build
(`indexing.reset: true`); incremental runs leave them.

## Analyzers

- **Analyzers** come from `indexing.opensearch.language_analyzers`. Every
  language with a profile has one by default: `ar: arabic`, `de: german`,
  `en: english`, `es: spanish`, `fr: french`, `hi: hindi`, `it: italian`,
  `pt: portuguese`, `ru: russian` and `th: thai` (OpenSearch's language
  analyzers: stop words and stemming, dictionary word segmentation for
  Thai), `ja: cjk` and `zh: cjk` (overlapping character pairs, so "首都"
  matches inside "日本の首都は"; no plugin), `ko: nori`, and `he: standard`
  and `vi: standard` (OpenSearch has no built-in Hebrew or Vietnamese
  analyzer; a plugin's can be named instead). Lao, Khmer and Myanmar
  (`lo`, `km`, `my`), written without spaces between words, get
  `icu_words`, which the indexer defines from the `analysis-icu` plugin's
  `icu_tokenizer` (dictionary word segmentation; every Amazon OpenSearch
  Service domain includes the plugin): `standard` kept a whole run of their
  letters as one token, so a word inside it matched nothing lexically (on
  FLORES-200 dev a query word's documents were found at 0.04-0.14 recall
  with `standard`, 0.33-0.50 with `icu_tokenizer`). A cluster without the
  plugin keeps `default_analyzer` for them (one WARNING), and an index built
  before keeps its analyzer: a reset (`indexing.reset: true`) rebuilds it
  with `icu_words`. The embedded engine splits such a run into character
  pairs, as for Thai. A language without an entry uses `default_analyzer`.
  Amazon OpenSearch Service lists the analysis plugins per engine version
  ([Plugins by engine version](https://docs.aws.amazon.com/opensearch-service/latest/developerguide/supported-plugins.html),
  read 2026-12-14): **Hebrew Analysis** (OpenSearch 2.11 or later),
  **Vietnamese Analysis**, **Ukrainian Analysis** and **Stempel Polish
  Analysis** among them, and **ICU Analysis** included on all domains. An
  optional plugin is a `ZIP-PLUGIN` package: associate it with the domain
  first (the console's **Packages** page or the `AssociatePackage` API;
  [Importing and managing packages](https://docs.aws.amazon.com/opensearch-service/latest/developerguide/custom-packages.html),
  read 2026-12-14), check it with `GET _cat/plugins?v`, then map the
  language to the analyzer the plugin registers (its documentation names
  it) in `language_analyzers`, for example `he: <the plugin's analyzer>`.
  Like any analyzer change, that takes one `indexing.reset: true` run. The embedded engine of `backend: local` stems the
  stemming languages with Snowball (from the `[local]` extra), Arabic, Hindi
  and Persian with ports of the Lucene filters OpenSearch's analyzers use (so
  "الأرض" finds "والأرض" and "चंद्रमा" finds "चन्द्रमा" on both), and splits a
  Thai run into character pairs; it drops stop words only under `english` and
  `cjk`, whose chain it follows as OpenSearch's does (`cjk`, and
  `cjk_script_split` too, folds fullwidth Latin and halfwidth Kana: "ＡＢＣ"
  matches "abc"). Chunk `text` is analyzed for
  `source_language`, and the graph indexes for the index language, so set it
  to the corpus language even without translation: with `source_language:
  en` a Korean corpus keeps words with their particles ("홍길동으로부터") as
  single tokens. Changing it changes the mapping: an incremental run stops
  (`was built for other language settings`) until one `indexing.reset: true`
  run. The loading stage samples the corpus (the first 2,000 characters of
  20 documents; an incremental run, which reads only its new and changed
  documents, takes the unchanged ones from their stored text, each part
  its share of the corpus) and logs a WARNING naming
  `processing.translation.source_language` (and `enabled`, above) when the
  sample disagrees with it: it reads as another language (it suggests that one's code), or
  little of its text is in the setting's script (not when the sample still
  reads as that language). Each document votes for the script most of its
  text is in (by what its letters carry in tokens: a Hangul syllable
  outweighs a Latin letter), and for a language only of that script, so an English
  document quoting a Korean file name, or too terse to name a language,
  is an English (Latin) one; the sample reads as the language of the
  script most documents are in, so one Korean document among English ones
  does not make it Korean. Languages of one script are told apart by their
  function words; the run goes on.
- **Unicode.** Text and queries are NFC-normalized, so decomposed Hangul (NFD)
  matches its composed form. A query is also searched (lexically and by its
  embedding) without the invisible format characters inside it (a zero-width
  space or soft hyphen pasted from a web page, direction marks; the zero-width
  joiners that spell Persian and Indic words stay), with full-width ASCII,
  half-width Katakana and ideographic spaces in their usual width, as a CJK
  analyzer folds them: "ＡＷＳ" finds what "AWS" does. Documents are indexed
  as written, so a soft hyphen inside a document's word still keeps it from
  matching the word typed plainly.
- **Other languages.** `source_language` and `target_language` take the
  codes with a language profile (`ar`, `de`, `en`, `es`, `fr`, `he`, `hi`,
  `it`, `ja`, `ko`, `pt`, `ru`, `th`, `vi`, `zh`) or any other BCP-47
  language code (`sw`, `fa`; a region is dropped, `pt-BR` is `pt`). A code
  without a profile logs one WARNING and gets the defaults: OpenSearch's
  built-in analyzer of the language where it has one (`nl`: `dutch`, `sv`:
  `swedish`, `tr`: `turkish`, ...; the default `language_analyzers` lists
  them), else the `default_analyzer`, English declines, and prompts that
  name the language by its code. Its script is not known either, so the
  script of a text says nothing of it: a Persian corpus under `fa` is not
  warned of as Arabic text, and on a Persian index a Persian question is
  not read as Arabic (nor a Ukrainian one as Russian on a `uk` index) and
  is searched as written. Only function words then tell a query's or a
  corpus's language (an English corpus under `fa` is warned of); a
  question in another script than the index language's, such as a
  Russian one on a Persian index, is searched untranslated too: its lexical
  half then matches only the words written in the question's own language,
  and only its vector half matches across languages. `nn` (Nynorsk) gets `norwegian`, whose
  stemmer and stop words are Bokmål's. An index built before the default
  named its language keeps the `default_analyzer` its fields were built
  with (one WARNING per run) until an `indexing.reset: true` run, also
  with a `language_analyzers` you set (the CDK stack sets `ko`) that gives
  the language the default's analyzer (each field by the language it
  holds); a language you give another
  analyzer is followed (a field built otherwise stops the run). A built-in stemmer can miss a root: on an
  Amazon OpenSearch Service domain (OpenSearch 2.19) `indonesian` reduced
  "pemasok" to "asok" and "mengirimkan" to "irim" while the roots "pasok"
  and "kirim" stayed, so a query of the root found no document (Lucene's
  Indonesian stemmer restores no nasal prefix); the vector and graph
  searches still match. A profile
  (`unified_kg_rag/domain/languages/profiles/`) is one module: its name,
  script, analyzer, decline and the words answers in it are read by.
- **The analyzer must exist on the cluster**, or the indexing stage fails
  with `the cluster has no analyzer '<name>'`. `nori` comes from the
  `analysis-nori` plugin: the
  [local OpenSearch container](./local-mode.md#local-stores-in-containers) has it, an Amazon
  OpenSearch Service domain only once its Nori package is associated (a
  blue/green deployment). The
  [CDK deployment](../../iac/README.md) therefore maps `ko` to
  `cjk_script_split`, which needs no plugin: the indexer defines it in each
  index from OpenSearch's built-in components, as the `cjk` analyzer
  (character bigrams) with a Hangul run split from the Latin letters or
  digits written next to it. `cjk` itself keeps "AWS를" as one token
  (`aws를`), so a lexical query for "S3", or for "AWS" beside a Korean word,
  missed Korean text that writes a particle after the term; `cjk_script_split` yields `aws`, `를`, as `nori`
  and the embedded engine do. Japanese and Chinese need no split (`cjk`
  already separates Latin letters and digits from Han and Kana).
  `-c opensearch_nori_package=true` associates the package and maps `ko`
  to `nori` ([Korean with Nori](../operations.md#korean-with-nori)).

## Embedding model

The default embedding model (`amazon.titan-embed-text-v2:0`) is optimized for
English. On a corpus indexed in another language its vectors put the right
text unit first less often, slightly in Spanish and German and far less often
in Thai and Greek; in Thai, Greek and Korean, hybrid search gained nothing
over keywords alone. `cohere.embed-v4:0` scored higher in every language both
were measured in
([Embedding model by language](../concepts/defaults-and-evidence.md#embedding-model-by-language)).
The default reranker evened the two out (measured in Thai), so the choice
matters most without one (`providers.rerank.kind: none`), and a corpus
translated into English does not need it. Choose before the first build:

```yaml
models:
  embedding:
    model_id: "cohere.embed-v4:0"
```

A later change needs one run with `indexing.reset: true`. On an index you
cannot rebuild, a larger `search.hybrid.lexical_weight` recovered part of the
difference in most of the languages measured (same page).

## Chunk sizes

The chunk sizes count tokens by default (`processing.chunking.length_unit:
tokens`, a local estimate, no model call), so a Korean, Japanese or Chinese
chunk holds as many tokens as an English one: at most 2,000, inside the
4,096-token document limit of Cohere Rerank 3.5. English text chunks as it
did at the character sizes four times as large. Counted in characters
(`length_unit: chars`), a Hangul, Han or Kana character is about one token,
so an 8,000-character Korean chunk is ~6,000 tokens and the reranker never
sees its tail; give every size in characters then, and halve them for these
scripts:

```yaml
processing:
  chunking:
    length_unit: chars
    min_chunk_size: 500
    max_chunk_size: 4000
    chunk_overlap: 250
    fallback_chunk_size: 2400
    pre_chunk_size: 25000
    pre_chunk_overlap: 250
```

Switching the unit re-chunks the corpus and re-extracts its documents (an
incremental run re-extracts every document of the scope).

The `text_chunking` stage warns in two cases, and neither stops the run:
when the sizes count characters and the corpus's characters cost at least
twice English text's estimated tokens (Han, Hangul, Kana, Thai, Greek,
Hebrew, Devanagari, Arabic, and the other Indic, Southeast Asian, Caucasian
and Ethiopic scripts, whose characters cost one to three tokens each:
[token estimate](../concepts/defaults-and-evidence.md#token-estimate)), and when text units are estimated over the
embedding model's input (the count and the longest), which embeds only the
start of a longer one. Each names the size setting that made the units.

## Evaluating Korean and CJK answers

The `answer_match` evaluator tolerates Korean particles and units, ignores
spacing next to CJK letters and reads the yes/no answers of every profiled
language but Thai ("Não, ele não fez" answers no, "não há dúvida" does not); under the default normalization token F1 counts a Han, Hangul or
Kana letter as a token (character F1), while exact match still under-counts
an answer with a particle. Thai, Lao, Myanmar and Khmer, which write no
spaces between words either, are matched and token-scored the same way, and
a Hebrew or Arabic prefixed particle before a gold word ("בירושלים",
"وبيروت") is tolerated as a Korean particle after one is. An answer in German, Spanish, French, Italian or
Portuguese (the question's language) also drops that language's articles
and reads its number words and its words and phrases for none ("aucun",
"no hay", "il n'y a pas de") in place of the English ones (Spanish "no" is
no zero). A `number` item asks one thing in every language: whether the
answer's first line states the gold. A gold other than 0 matches when the
line writes it anywhere (digits, number words, Korean and Han numerals); a
gold of 0 matches a statement of none ("No hay proveedores", "仕入先はあり
ません", "공급업체는 없습니다") with no number the question does not write
("En el lote 7 no hay proveedores" asked about lot 7 is 0). Which number
is the count is left to the LLM judges. The rule and its limits:
[`answer_match`](../reference/evaluation-output.md#answer_match).

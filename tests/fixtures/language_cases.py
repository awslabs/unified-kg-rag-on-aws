# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""The regression corpus of language detection (a question's and a corpus
sample's), router answers and name folding: every case the query reviews rv9 to rv14 (and the evaluation and
surfaces reviews since) probed or reported, with the answer they stated as
right.

A case the code answers otherwise is a documented trade-off: it carries
the answer the code gives and why (``Tradeoff``), so a change that moves
it fails like a regression does and says which way it moved. Names are
synthetic (the reviews' customer-like ones replaced). Measured by
``tests/unit/test_language_cases.py``; ``corpus_score`` gives the pass
rate against the stated answers.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass

__all__ = [
    "CORPORA",
    "COVERS",
    "DETECTION",
    "DOCUMENT_BREAK",
    "ROUTER",
    "Case",
    "Tradeoff",
    "corpus_documents",
    "corpus_score",
]


@dataclass(frozen=True)
class Tradeoff:
    """What the code answers instead of a case's stated answer, and why."""

    answer: object
    why: str


@dataclass(frozen=True)
class Case:
    """One probe: ``text`` and the ``expected`` answer the review stated;
    ``context`` is the index language a detection falls back to, or the
    mention a stored name covers."""

    text: str
    expected: object
    context: str | None
    source: str
    tradeoff: Tradeoff | None = None

    @property
    def answer(self) -> object:
        """What the code is pinned to answer."""
        return self.tradeoff.answer if self.tradeoff is not None else self.expected


def corpus_score(
    cases: Iterable[Case], read: Callable[[Case], object]
) -> tuple[int, int]:
    """How many of ``cases`` ``read`` answers as stated, of how many."""
    cases = list(cases)
    return sum(read(case) == case.expected for case in cases), len(cases)


PHRASE = (
    "A lowercase English phrase holding a function word, in a short Korean, "
    "Japanese or Chinese question: one function word against one run, which "
    "no rule tells from an English question quoting a name (rv12 query 1: "
    "debatable)."
)
MANY_NAMES = (
    "More runs of another script than function words: an English question "
    "listing three names, or a spaced one of three words, reads as their "
    "script (old code alike; rv12 query low)."
)
NO_WORD = (
    "No function word: the question's other script decides, not the index "
    "language (old code alike; rv12 query low)."
)
SHOUTED = (
    'Fewer than three all-caps words are acronyms ("ES index", "AI ethics"), '
    "so a two-word shouted question holds no function word: a shouted text "
    "is read lowercased from three words (rv13 query 1)."
)
NO_PROFILE = (
    "A language without a profile (tr, pl, nl, sv, id, el, uk, fa) has no "
    "words of its own to read: it reads as its script's profiled language "
    "or the index language."
)
TITLE_RUN = (
    "A capitalised first word that is no function word opens a name run "
    'with the capitalised words after it ("Has Acme Corp" is fixed by '
    '"has", "¿Por qué Orion Labs", "List The Vendors Of" are not): the '
    "run's words count for nothing."
)
COMMAND_NAME = (
    'A command whose other words are all a name ("Explain the Kestrel Depot '
    '物流") reads as a name of a capitalised word, an article and a capitalised '
    'word ("Alexander the Great 의 업적은?"): no rule tells the verb from the '
    "name's first word without a word list of verbs (rv26 algo-ret 1)."
)
LOWERCASE_COMMAND = (
    'A lowercase command ("find the Umbra Freight orders for 서울") opens on '
    "no sentence capital, so its article opens the name as in an English "
    'phrase quoted in a Korean question ("with the Globex Sensors 계약 조건은?"): '
    "no rule tells the two apart without a word list of verbs (rv27 algo-ret 1)."
)
NOUN_LED_FRAGMENT = (
    'A noun-led English fragment in a CJK frame ("Kestrel the Group report 의 '
    '조건은?") reads as English: a capitalised head, an article and an English '
    'word outside the names is the shape of "List the Vendors", and no rule '
    "tells the two apart without a word list of verbs. The head is "
    "ungrammatical English, so the case is expected to be rare (rv28 algo-ret)."
)
QUOTING = (
    "An English question quoting a name reads as English: the rv11 M5 "
    'matrix pins "Who is the CEO of {n}?" so for every script (the probe\'s '
    "expectation is debatable)."
)
SHARED_WORD = (
    'Italian and Portuguese both write "quanto", but only Italian\'s list '
    "holds it: listed for both it would tie them, and an Italian question "
    'with no other word ("Quanto vale l\'azienda?" on an English index) would '
    "read as the index language; the Portuguese words left are an article "
    '("o") and content words (rv13 query 4, rv14 query 4).'
)
SHARED_TIE = (
    'Its one function word ("como") is Spanish and Portuguese alike: tied, '
    "they leave the index language, a third one too, and so does a tie "
    "beside a word no list holds, a verb or an article only one of them "
    'writes ("Como funciona?" on an English or Korean index, "Como faço '
    'para cancelar?", "Como funciona o contrato?" on a Spanish one; rv14 '
    "query 4, rv15 query)."
)
NO_LISTED_WORD = (
    'No word of the text is in its language\'s list ("Comparar" is a verb, '
    '"tại sao" and "bị" are not in the Vietnamese one): the index language '
    "reads (rv14 query)."
)
URL_LETTERS = (
    "A URL's letters count in the script totals, so a Cyrillic domain "
    "outweighs one Korean word (pre-existing; rv14 query low)."
)
QUOTED_SENTENCE = (
    "A quoted German sentence holds more function words than the English "
    "words around it."
)


DETECTION: tuple[Case, ...] = (
    Case("AI 모델 추천", "ko", "ko", "rv12 query 1"),
    Case("AI란?", "ko", "ko", "rv12 query 1"),
    Case("AI 에이전트란?", "ko", "ko", "rv12 query 1"),
    Case("AI 윤리 가이드", "ko", "ko", "rv12 query 1"),
    Case("AI 도입 사례는?", "ko", "ko", "rv12 query 1"),
    Case("생성형 AI 활용 사례", "ko", "ko", "rv12 query 1"),
    Case("AIとは", "ja", "ja", "rv12 query 1"),
    Case("AIとは何ですか", "ja", "ja", "rv12 query 1"),
    Case("AIの導入事例", "ja", "ja", "rv12 query 1"),
    Case("AI是什么", "zh", "zh", "rv12 query 1"),
    Case("AI的应用场景", "zh", "zh", "rv12 query 1"),
    Case("OS 업데이트 방법", "ko", "ko", "rv12 query 1"),
    Case("OS 설치", "ko", "ko", "rv12 query 1"),
    Case("ES 인덱스 설정", "ko", "ko", "rv12 query 1"),
    Case("ES 클러스터 상태", "ko", "ko", "rv12 query 1"),
    Case("ES6 문법 정리", "ko", "ko", "rv12 query 1"),
    Case("PER 계산법", "ko", "ko", "rv12 query 1"),
    Case("PER와 PBR 비교", "ko", "ko", "rv12 query 1"),
    Case("EST 시간대", "ko", "ko", "rv12 query 1"),
    Case("COM 포트 설정", "ko", "ko", "rv12 query 1"),
    Case("DEL 키 사용법", "ko", "ko", "rv12 query 1"),
    Case("to-do 앱 추천", "ko", "ko", "rv12 query 1"),
    Case("how-to 가이드", "ko", "ko", "rv12 query 1"),
    Case("what-if 분석", "ko", "ko", "rv12 query 1"),
    Case("proof of concept 일정", "ko", "ko", "rv12 query 1", Tradeoff("en", PHRASE)),
    Case("out of memory 에러 해결", "ko", "ko", "rv12 query 1"),
    Case("state of the art 모델", "ko", "ko", "rv12 query 1", Tradeoff("en", PHRASE)),
    Case("this 키워드", "ko", "ko", "rv12 query 1", Tradeoff("en", PHRASE)),
    Case("with 문 사용법", "ko", "ko", "rv12 query 1"),
    Case("is 연산자", "ko", "ko", "rv12 query 1", Tradeoff("en", PHRASE)),
    Case("OSのアップデート", "ja", "ja", "rv12 query 1"),
    Case("ESクラスタの設定", "ja", "ja", "rv12 query 1"),
    Case("ES集群配置", "zh", "zh", "rv12 query 1"),
    Case("OS升级", "zh", "zh", "rv12 query 1"),
    Case("to-doアプリ", "ja", "ja", "rv12 query 1"),
    Case("DO 모델 성능", "ko", "ko", "rv12 query 1"),
    Case("AI модели", "ru", "ru", "rv12 query 1"),
    Case("Что такое AI?", "ru", "ru", "rv12 query 1"),
    Case("ES кластер", "ru", "ru", "rv12 query 1"),
    Case("ИИ и AI", "ru", "ru", "rv12 query 1"),
    Case("UNO 보드 사용법", "ko", "ko", "rv12 query 1"),
    Case("CHO 회사 실적", "ko", "ko", "rv12 query 1"),
    Case("QUI 시스템", "ko", "ko", "rv12 query 1"),
    Case("AWS AI 서비스 비교", "ko", "ko", "rv12 query 1"),
    Case("AI와 ML 차이", "ko", "ko", "rv12 query 1"),
    Case("AIとMLの違い", "ja", "ja", "rv12 query 1"),
    Case("AI和ML的区别", "zh", "zh", "rv12 query 1"),
    Case("AWS의 S3와 EC2 비교", "ko", "ko", "rv12 probe"),
    Case("A와 B 차이", "ko", "ko", "rv12 probe"),
    Case("A와 B의 차이는?", "ko", "ko", "rv12 probe"),
    Case("AとBの違い", "ja", "ja", "rv12 probe"),
    Case("AとBの違いは？", "ja", "ja", "rv12 probe"),
    Case("A和B的区别", "zh", "zh", "rv12 probe"),
    Case("A和B的区别是什么", "zh", "zh", "rv12 probe"),
    Case("Plan A 또는 Plan B?", "ko", "ko", "rv12 probe"),
    Case("a 값은?", "ko", "ko", "rv12 probe"),
    Case("x와 y의 상관관계", "ko", "ko", "rv12 probe"),
    Case("S3 bucket in us-east-1 설정 방법", "ko", "ko", "rv12 probe"),
    Case("pip install 에러 해결", "ko", "ko", "rv12 probe"),
    Case("what is RAG 설명", "ko", "ko", "rv12 probe", Tradeoff("en", PHRASE)),
    Case("on-premise 이전 비용", "ko", "ko", "rv12 probe"),
    Case("log in 안 됨", "ko", "ko", "rv12 probe"),
    Case("S3 bucket in us-east-1の設定方法", "ja", "ja", "rv12 probe"),
    Case("on-premiseからの移行コスト", "ja", "ja", "rv12 probe"),
    Case("Amazon Bedrockとは何ですか？", "ja", "ja", "rv12 probe"),
    Case("Amazon Bedrock is何ですか？", "ja", "ja", "rv12 probe"),
    Case("on-premise迁移的成本是多少", "zh", "zh", "rv12 probe"),
    Case("Amazon S3 和 EC2 的区别是什么", "zh", "zh", "rv12 probe"),
    Case("log in 失败怎么办", "zh", "zh", "rv12 probe"),
    Case("e-mail 발송 실패", "ko", "ko", "rv12 probe"),
    Case("to-do 리스트 앱", "ko", "ko", "rv12 probe"),
    Case("add-on 설치", "ko", "ko", "rv12 probe"),
    Case("set up 가이드", "ko", "ko", "rv12 probe"),
    Case("sign in 오류", "ko", "ko", "rv12 probe"),
    Case("Как настроить S3 bucket in us-east-1?", "ru", "ru", "rv12 probe"),
    Case("Сравни A и B", "ru", "ru", "rv12 probe"),
    Case("Что такое AWS и EC2?", "ru", "ru", "rv12 probe"),
    Case("AWS или Azure", "ru", "ru", "rv12 probe"),
    Case("log in не работает", "ru", "ru", "rv12 probe"),
    Case("Как сделать log in", "ru", "ru", "rv12 probe"),
    Case("Is 아크미 a vendor?", "ko", "ko", "rv12 probe", Tradeoff("en", QUOTING)),
    Case("Who is the CEO of 한빛전자?", "en", "en", "rv12 probe"),
    Case("Who is 한빛전자?", "en", "en", "rv12 probe"),
    Case("Compare 한빛전자 and 아크미", "en", "en", "rv12 probe"),
    Case(
        "Compare 한빛전자, 아크미 and 오리온",
        "en",
        "en",
        "rv12 probe",
        Tradeoff("ko", MANY_NAMES),
    ),
    Case("Is 株式会社アクメ a supplier of 阿克米集团?", "en", "en", "rv12 probe"),
    Case("What does 株式会社 アクメ make?", "en", "en", "rv12 probe"),
    Case("Who founded 한빛 전자?", "en", "en", "rv12 probe"),
    Case(
        "Who founded 한빛 전자 그룹?",
        "en",
        "en",
        "rv12 probe",
        Tradeoff("ko", MANY_NAMES),
    ),
    Case(
        "What is the relation between Иван Петров and Ольга Смирнова?",
        "en",
        "en",
        "rv12 probe",
    ),
    Case("Who is Иван Петров?", "en", "en", "rv12 probe"),
    Case("Who are Иван, Ольга and Пётр?", "en", "en", "rv12 probe"),
    Case("CEO 한빛전자?", "en", "en", "rv12 probe", Tradeoff("ko", NO_WORD)),
    Case("한빛전자 CEO?", "en", "en", "rv12 probe", Tradeoff("ko", NO_WORD)),
    Case("한빛전자 revenue 2023", "en", "en", "rv12 probe", Tradeoff("ko", NO_WORD)),
    Case("SUPPLIERS OF 한빛전자?", "en", "en", "rv12 probe", Tradeoff("ko", SHOUTED)),
    Case("WHO IS THE CEO OF 한빛전자?", "en", "en", "rv12 probe"),
    Case("Ivan Petrov (Иван Петров) — who is he?", "en", "en", "rv12 probe"),
    Case("The Who played where?", "en", "en", "rv12 probe"),
    Case("Who wrote The Lord of the Rings?", "en", "en", "rv12 probe"),
    Case(
        "Who is 한빛전자's CEO, and what is The Walt Disney Company?",
        "en",
        "en",
        "rv12 probe",
    ),
    Case("Wie viele Lieferanten hat 한빛전자?", "de", "de", "rv12 probe"),
    Case("Welche Verträge hat Die Bahn mit 한빛전자?", "de", "de", "rv12 probe"),
    Case("Wer ist der Geschäftsführer von 한빛전자?", "de", "de", "rv12 probe"),
    Case("Wer Ist Der Geschäftsführer Von 한빛전자?", "de", "de", "rv12 probe"),
    Case("Qui dirige 한빛전자 ?", "fr", "fr", "rv12 probe"),
    Case("Quels Sont Les Fournisseurs De 한빛전자 ?", "fr", "fr", "rv12 probe"),
    Case("¿Quién dirige 한빛전자?", "es", "es", "rv12 probe"),
    Case("¿Cuántos proveedores tiene 한빛전자?", "es", "es", "rv12 probe"),
    Case("Quem dirige a 한빛전자?", "pt", "pt", "rv12 probe"),
    Case("Chi dirige 한빛전자?", "it", "it", "rv12 probe"),
    Case("Ai là CEO của 한빛전자?", "vi", "vi", "rv12 probe"),
    Case("Giám đốc của 株式会社アクメ là ai?", "vi", "vi", "rv12 probe"),
    Case(
        "한빛전자 şirketinin CEO'su kim?",
        "tr",
        "en",
        "rv12 probe",
        Tradeoff("ko", NO_PROFILE),
    ),
    Case(
        "Kto jest prezesem 한빛전자?",
        "pl",
        "en",
        "rv12 probe",
        Tradeoff("ko", NO_PROFILE),
    ),
    Case(
        "Wie is de CEO van 한빛전자?",
        "nl",
        "en",
        "rv12 probe",
        Tradeoff("en", NO_PROFILE),
    ),
    Case(
        "Vem är VD för 한빛전자?", "sv", "en", "rv12 probe", Tradeoff("ko", NO_PROFILE)
    ),
    Case("Siapa CEO 한빛전자?", "id", "en", "rv12 probe", Tradeoff("ko", NO_PROFILE)),
    Case(
        "Is 한빛전자 bigger than 아크미, 오리온 and 미래?",
        "en",
        "en",
        "rv12 probe",
        Tradeoff("ko", MANY_NAMES),
    ),
    Case("Who are the CEOs of 한빛전자, 아크미 and 오리온?", "en", "en", "rv12 probe"),
    Case("한빛전자의 CEO는 who인가요?", "ko", "ko", "rv12 probe"),
    Case("이 문서에서 the vendor는 누구야?", "ko", "ko", "rv12 probe"),
    Case("이 계약의 terms and conditions 요약", "ko", "ko", "rv12 probe"),
    Case("terms and conditions 요약", "ko", "ko", "rv12 probe", Tradeoff("en", PHRASE)),
    Case(
        "terms and conditionsの要約", "ja", "ja", "rv12 probe", Tradeoff("en", PHRASE)
    ),
    Case(
        "terms and conditions的摘要", "zh", "zh", "rv12 probe", Tradeoff("en", PHRASE)
    ),
    Case("the vendor 누구?", "ko", "ko", "rv12 probe", Tradeoff("en", PHRASE)),
    Case("Q&A 정리", "ko", "ko", "rv12 probe"),
    Case("R&D 투자 현황", "ko", "ko", "rv12 probe"),
    Case("Что такое terms and conditions?", "ru", "ru", "rv12 probe"),
    Case(
        "Who is the CEO of 株式会社アクメ",
        "ja",
        "ja",
        "rv12 probe",
        Tradeoff("en", QUOTING),
    ),
    Case("ما هو AWS S3 و EC2؟", "ar", "ar", "rv12 probe"),
    Case(
        "Τι είναι το AWS S3 και το EC2;",
        "el",
        "en",
        "rv12 probe",
        Tradeoff("en", NO_PROFILE),
    ),
    Case("מה זה S3 ו-EC2 של AWS?", "he", "he", "rv12 probe"),
    Case("AWS S3 और EC2 में क्या अंतर है?", "hi", "hi", "rv12 probe"),
    Case("AWS S3 และ EC2 ต่างกันอย่างไร", "th", "th", "rv12 probe"),
    Case("Що таке AWS S3 і EC2?", "uk", "en", "rv12 probe", Tradeoff("ru", NO_PROFILE)),
    Case("Что такое S3 in AWS?", "ru", "ru", "rv12 probe"),
    Case("В чём разница a и b?", "ru", "ru", "rv12 probe"),
    Case("Did Orion Labs sign a contract with 한빛물산?", "en", "en", "rv11 probe"),
    Case("Does Acme Robotics supply 株式会社アクメ?", "en", "en", "rv11 probe"),
    Case("Does Acme Robotics supply 아크미?", "en", "en", "rv11 probe"),
    Case("Is Acme Robotics owned by 阿克米集团?", "en", "en", "rv11 probe"),
    Case("Who Is The CEO Of 한빛물산?", "en", "en", "rv11 probe"),
    Case("How Many Vendors Does 株式会社アクメ Have?", "en", "en", "rv11 probe"),
    Case("What Is The Revenue Of Иван Петров Holdings?", "en", "en", "rv11 probe"),
    Case("When did Acme acquire Ωmega Corp?", "en", "en", "rv11 probe"),
    Case("What is the α coefficient in the Acme model?", "en", "en", "rv11 probe"),
    Case("Where is the 東京 office of Orion Labs?", "en", "en", "rv11 probe"),
    Case("Where Is The 東京 Office?", "en", "en", "rv11 probe"),
    Case("Why did Orion Labs drop 아크미?", "en", "en", "rv11 probe"),
    Case(
        "List The Vendors Of 아크미",
        "en",
        "en",
        "rv11 probe",
        Tradeoff("ko", TITLE_RUN),
    ),
    Case(
        "Explain the relationship between Orion Labs and 株式会社アクメ",
        "en",
        "en",
        "rv11 probe",
    ),
    Case(
        "Summarize 株式会社アクメ's contracts",
        "en",
        "en",
        "rv11 probe",
        Tradeoff("ja", NO_WORD),
    ),
    Case("Has Orion Labs Inc. ever worked with 한빛전자?", "en", "en", "rv11 probe"),
    Case("Can You Compare 한빛전자 And 아크미?", "en", "en", "rv11 probe"),
    Case("iPhone and iPad 비교", "ko", "en", "rv11 probe"),
    Case("eBay and Amazon 관계는?", "ko", "en", "rv11 probe"),
    Case("Compare Hanbit and Orion 전자", "ko", "en", "rv11 probe"),
    Case("Bank of America의 CEO", "ko", "en", "rv11 probe"),
    Case("the Acme 계약 조건은?", "ko", "en", "rv11 probe"),
    Case("Bank of America and Wells Fargoの関係は？", "ja", "en", "rv11 probe"),
    Case("Bank of America and Wells Fargo有什么关系？", "zh", "en", "rv11 probe"),
    Case(
        "Bank of America和the Walt Disney Company是什么关系？", "zh", "en", "rv11 probe"
    ),
    Case("University of Tokyo와 University of Kyoto 비교", "ko", "en", "rv11 probe"),
    Case("Какова связь Bank of America и Wells Fargo?", "ru", "en", "rv11 probe"),
    Case("ما علاقة Bank of America و Wells Fargo؟", "ar", "en", "rv11 probe"),
    Case(
        "Bank of America และ Wells Fargo เกี่ยวข้องกันอย่างไร", "th", "en", "rv11 probe"
    ),
    Case(
        "Ποια είναι η σχέση της Bank of America με την Wells Fargo;",
        "el",
        "en",
        "rv11 probe",
        Tradeoff("en", NO_PROFILE),
    ),
    Case("מה הקשר בין Bank of America ל-Wells Fargo?", "he", "en", "rv11 probe"),
    Case("Bank of America और Wells Fargo का संबंध", "hi", "en", "rv11 probe"),
    Case(
        "Який зв'язок між Bank of America та Wells Fargo?",
        "uk",
        "en",
        "rv11 probe",
        Tradeoff("ru", NO_PROFILE),
    ),
    Case(
        "رابطه Bank of America و Wells Fargo چیست؟",
        "fa",
        "en",
        "rv11 probe",
        Tradeoff("ar", NO_PROFILE),
    ),
    Case(
        "Mối quan hệ giữa Bank of America và Wells Fargo là gì?",
        "vi",
        "en",
        "rv11 probe",
    ),
    Case(
        "Quelle est la relation entre Bank of America et Wells Fargo ?",
        "fr",
        "en",
        "rv11 probe",
    ),
    Case(
        "Wie hängen Bank of America und Wells Fargo zusammen?", "de", "en", "rv11 probe"
    ),
    Case(
        "¿Qué relación hay entre Bank of America y Wells Fargo?",
        "es",
        "en",
        "rv11 probe",
    ),
    Case(
        "Qual é a relação entre Bank of America e Wells Fargo?",
        "pt",
        "en",
        "rv11 probe",
    ),
    Case(
        "Qual è il rapporto tra Bank of America e Wells Fargo?",
        "it",
        "en",
        "rv11 probe",
    ),
    Case("¿Cuántos empleados tiene la empresa?", "es", "en", "rv11 probe"),
    Case("Quanti dipendenti ha l'azienda?", "it", "en", "rv11 probe"),
    Case("Quanto costa il contratto?", "it", "en", "rv11 probe"),
    Case(
        "Quanto custa o contrato?",
        "pt",
        "en",
        "rv11 probe",
        Tradeoff("it", SHARED_WORD),
    ),
    Case("Chi ha firmato il contratto con Acme?", "it", "en", "rv11 probe"),
    Case("Il fornitore tem un contratto?", "it", "en", "rv11 probe"),
    Case("Hay proveedores en Madrid?", "es", "en", "rv11 probe"),
    Case("Há fornecedores em Lisboa?", "pt", "en", "rv11 probe"),
    Case("Ci sono fornitori a Milano?", "it", "en", "rv11 probe"),
    Case("Quanti contratti ha Acme con Orion?", "it", "en", "rv11 probe"),
    Case("Come si chiama il direttore?", "it", "en", "rv11 probe"),
    Case("Como se llama el director?", "es", "en", "rv11 probe"),
    Case("Como se chama o diretor?", "pt", "en", "rv11 probe"),
    Case("Cosa fa Acme?", "it", "en", "rv11 probe"),
    Case("Dove si trova la sede?", "it", "en", "rv11 probe"),
    Case("Il contratto tiene conto delle penali?", "it", "en", "rv11 probe"),
    Case("Why did Orion Labs drop 한빛전자?", "en", "en", "rv11 query 1/5"),
    Case("Why did Orion Labs drop 한빛전자?", "en", "ko", "rv11 query 1/5"),
    Case("When did Orion Labs acquire 한빛전자?", "en", "en", "rv11 query 1/5"),
    Case("When did Orion Labs acquire 한빛전자?", "en", "ko", "rv11 query 1/5"),
    Case("Does Orion Labs supply 한빛전자?", "en", "en", "rv11 query 1/5"),
    Case("Does Orion Labs supply 한빛전자?", "en", "ko", "rv11 query 1/5"),
    Case("Is Orion Labs a vendor of 한빛전자?", "en", "en", "rv11 query 1/5"),
    Case("Is Orion Labs a vendor of 한빛전자?", "en", "ko", "rv11 query 1/5"),
    Case("How much did Orion Labs pay 한빛전자?", "en", "en", "rv11 query 1/5"),
    Case("How much did Orion Labs pay 한빛전자?", "en", "ko", "rv11 query 1/5"),
    Case("What did Acme Corp sign with 한빛전자?", "en", "en", "rv11 query 1/5"),
    Case("What did Acme Corp sign with 한빛전자?", "en", "ko", "rv11 query 1/5"),
    Case(
        "Which products does Acme Corp buy from 한빛전자?", "en", "en", "rv11 query 1/5"
    ),
    Case(
        "Which products does Acme Corp buy from 한빛전자?", "en", "ko", "rv11 query 1/5"
    ),
    Case("Who at Acme Corp negotiated with 한빛전자?", "en", "en", "rv11 query 1/5"),
    Case("Who at Acme Corp negotiated with 한빛전자?", "en", "ko", "rv11 query 1/5"),
    Case(
        "Did Acme Corp terminate the 한빛전자 contract?", "en", "en", "rv11 query 1/5"
    ),
    Case(
        "Did Acme Corp terminate the 한빛전자 contract?", "en", "ko", "rv11 query 1/5"
    ),
    Case(
        "What is the relationship between Acme Corp and 한빛전자?",
        "en",
        "en",
        "rv11 query 1/5",
    ),
    Case(
        "What is the relationship between Acme Corp and 한빛전자?",
        "en",
        "ko",
        "rv11 query 1/5",
    ),
    Case("How is 한빛전자 related to Acme Corp?", "en", "en", "rv11 query 1/5"),
    Case("How is 한빛전자 related to Acme Corp?", "en", "ko", "rv11 query 1/5"),
    Case("Where does 한빛전자 ship to?", "en", "en", "rv11 query 1/5"),
    Case("Where does 한빛전자 ship to?", "en", "ko", "rv11 query 1/5"),
    Case("Who is the CEO of 한빛전자?", "en", "ko", "rv11 query 1/5"),
    Case("Has Acme Corp ever audited 한빛전자?", "en", "en", "rv11 query 1/5"),
    Case("Has Acme Corp ever audited 한빛전자?", "en", "ko", "rv11 query 1/5"),
    Case("Compare Acme Corp with 한빛전자", "en", "en", "rv11 query 1/5"),
    Case("Compare Acme Corp with 한빛전자", "en", "ko", "rv11 query 1/5"),
    Case("Why did Orion Labs drop 株式会社アクメ?", "en", "en", "rv11 query 1/5"),
    Case("Why did Orion Labs drop 株式会社アクメ?", "en", "ja", "rv11 query 1/5"),
    Case("When did Orion Labs acquire 株式会社アクメ?", "en", "en", "rv11 query 1/5"),
    Case("When did Orion Labs acquire 株式会社アクメ?", "en", "ja", "rv11 query 1/5"),
    Case("Does Orion Labs supply 株式会社アクメ?", "en", "en", "rv11 query 1/5"),
    Case("Does Orion Labs supply 株式会社アクメ?", "en", "ja", "rv11 query 1/5"),
    Case("Is Orion Labs a vendor of 株式会社アクメ?", "en", "en", "rv11 query 1/5"),
    Case("Is Orion Labs a vendor of 株式会社アクメ?", "en", "ja", "rv11 query 1/5"),
    Case("How much did Orion Labs pay 株式会社アクメ?", "en", "en", "rv11 query 1/5"),
    Case("How much did Orion Labs pay 株式会社アクメ?", "en", "ja", "rv11 query 1/5"),
    Case("What did Acme Corp sign with 株式会社アクメ?", "en", "en", "rv11 query 1/5"),
    Case("What did Acme Corp sign with 株式会社アクメ?", "en", "ja", "rv11 query 1/5"),
    Case(
        "Which products does Acme Corp buy from 株式会社アクメ?",
        "en",
        "en",
        "rv11 query 1/5",
    ),
    Case(
        "Which products does Acme Corp buy from 株式会社アクメ?",
        "en",
        "ja",
        "rv11 query 1/5",
    ),
    Case(
        "Who at Acme Corp negotiated with 株式会社アクメ?", "en", "en", "rv11 query 1/5"
    ),
    Case(
        "Who at Acme Corp negotiated with 株式会社アクメ?", "en", "ja", "rv11 query 1/5"
    ),
    Case(
        "Did Acme Corp terminate the 株式会社アクメ contract?",
        "en",
        "en",
        "rv11 query 1/5",
    ),
    Case(
        "Did Acme Corp terminate the 株式会社アクメ contract?",
        "en",
        "ja",
        "rv11 query 1/5",
    ),
    Case(
        "What is the relationship between Acme Corp and 株式会社アクメ?",
        "en",
        "en",
        "rv11 query 1/5",
    ),
    Case(
        "What is the relationship between Acme Corp and 株式会社アクメ?",
        "en",
        "ja",
        "rv11 query 1/5",
    ),
    Case("How is 株式会社アクメ related to Acme Corp?", "en", "en", "rv11 query 1/5"),
    Case("How is 株式会社アクメ related to Acme Corp?", "en", "ja", "rv11 query 1/5"),
    Case("Where does 株式会社アクメ ship to?", "en", "en", "rv11 query 1/5"),
    Case("Where does 株式会社アクメ ship to?", "en", "ja", "rv11 query 1/5"),
    Case("Who is the CEO of 株式会社アクメ?", "en", "en", "rv11 query 1/5"),
    Case("Who is the CEO of 株式会社アクメ?", "en", "ja", "rv11 query 1/5"),
    Case("Has Acme Corp ever audited 株式会社アクメ?", "en", "en", "rv11 query 1/5"),
    Case("Has Acme Corp ever audited 株式会社アクメ?", "en", "ja", "rv11 query 1/5"),
    Case("Compare Acme Corp with 株式会社アクメ", "en", "en", "rv11 query 1/5"),
    Case("Compare Acme Corp with 株式会社アクメ", "en", "ja", "rv11 query 1/5"),
    Case("Why did Orion Labs drop 阿克米集团?", "en", "en", "rv11 query 1/5"),
    Case("Why did Orion Labs drop 阿克米集团?", "en", "zh", "rv11 query 1/5"),
    Case("When did Orion Labs acquire 阿克米集团?", "en", "en", "rv11 query 1/5"),
    Case("When did Orion Labs acquire 阿克米集团?", "en", "zh", "rv11 query 1/5"),
    Case("Does Orion Labs supply 阿克米集团?", "en", "en", "rv11 query 1/5"),
    Case("Does Orion Labs supply 阿克米集团?", "en", "zh", "rv11 query 1/5"),
    Case("Is Orion Labs a vendor of 阿克米集团?", "en", "en", "rv11 query 1/5"),
    Case("Is Orion Labs a vendor of 阿克米集团?", "en", "zh", "rv11 query 1/5"),
    Case("How much did Orion Labs pay 阿克米集团?", "en", "en", "rv11 query 1/5"),
    Case("How much did Orion Labs pay 阿克米集团?", "en", "zh", "rv11 query 1/5"),
    Case("What did Acme Corp sign with 阿克米集团?", "en", "en", "rv11 query 1/5"),
    Case("What did Acme Corp sign with 阿克米集团?", "en", "zh", "rv11 query 1/5"),
    Case(
        "Which products does Acme Corp buy from 阿克米集团?",
        "en",
        "en",
        "rv11 query 1/5",
    ),
    Case(
        "Which products does Acme Corp buy from 阿克米集团?",
        "en",
        "zh",
        "rv11 query 1/5",
    ),
    Case("Who at Acme Corp negotiated with 阿克米集团?", "en", "en", "rv11 query 1/5"),
    Case("Who at Acme Corp negotiated with 阿克米集团?", "en", "zh", "rv11 query 1/5"),
    Case(
        "Did Acme Corp terminate the 阿克米集团 contract?", "en", "en", "rv11 query 1/5"
    ),
    Case(
        "Did Acme Corp terminate the 阿克米集团 contract?", "en", "zh", "rv11 query 1/5"
    ),
    Case(
        "What is the relationship between Acme Corp and 阿克米集团?",
        "en",
        "en",
        "rv11 query 1/5",
    ),
    Case(
        "What is the relationship between Acme Corp and 阿克米集团?",
        "en",
        "zh",
        "rv11 query 1/5",
    ),
    Case("How is 阿克米集团 related to Acme Corp?", "en", "en", "rv11 query 1/5"),
    Case("How is 阿克米集团 related to Acme Corp?", "en", "zh", "rv11 query 1/5"),
    Case("Where does 阿克米集团 ship to?", "en", "en", "rv11 query 1/5"),
    Case("Where does 阿克米集团 ship to?", "en", "zh", "rv11 query 1/5"),
    Case("Who is the CEO of 阿克米集团?", "en", "en", "rv11 query 1/5"),
    Case("Who is the CEO of 阿克米集团?", "en", "zh", "rv11 query 1/5"),
    Case("Has Acme Corp ever audited 阿克米集团?", "en", "en", "rv11 query 1/5"),
    Case("Has Acme Corp ever audited 阿克米集团?", "en", "zh", "rv11 query 1/5"),
    Case("Compare Acme Corp with 阿克米集团", "en", "en", "rv11 query 1/5"),
    Case("Compare Acme Corp with 阿克米集团", "en", "zh", "rv11 query 1/5"),
    Case("Why did Orion Labs drop Иван Петров?", "en", "en", "rv11 query 1/5"),
    Case("Why did Orion Labs drop Иван Петров?", "en", "ru", "rv11 query 1/5"),
    Case("When did Orion Labs acquire Иван Петров?", "en", "en", "rv11 query 1/5"),
    Case("When did Orion Labs acquire Иван Петров?", "en", "ru", "rv11 query 1/5"),
    Case("Does Orion Labs supply Иван Петров?", "en", "en", "rv11 query 1/5"),
    Case("Does Orion Labs supply Иван Петров?", "en", "ru", "rv11 query 1/5"),
    Case("Is Orion Labs a vendor of Иван Петров?", "en", "en", "rv11 query 1/5"),
    Case("Is Orion Labs a vendor of Иван Петров?", "en", "ru", "rv11 query 1/5"),
    Case("How much did Orion Labs pay Иван Петров?", "en", "en", "rv11 query 1/5"),
    Case("How much did Orion Labs pay Иван Петров?", "en", "ru", "rv11 query 1/5"),
    Case("What did Acme Corp sign with Иван Петров?", "en", "en", "rv11 query 1/5"),
    Case("What did Acme Corp sign with Иван Петров?", "en", "ru", "rv11 query 1/5"),
    Case(
        "Which products does Acme Corp buy from Иван Петров?",
        "en",
        "en",
        "rv11 query 1/5",
    ),
    Case(
        "Which products does Acme Corp buy from Иван Петров?",
        "en",
        "ru",
        "rv11 query 1/5",
    ),
    Case("Who at Acme Corp negotiated with Иван Петров?", "en", "en", "rv11 query 1/5"),
    Case("Who at Acme Corp negotiated with Иван Петров?", "en", "ru", "rv11 query 1/5"),
    Case(
        "Did Acme Corp terminate the Иван Петров contract?",
        "en",
        "en",
        "rv11 query 1/5",
    ),
    Case(
        "Did Acme Corp terminate the Иван Петров contract?",
        "en",
        "ru",
        "rv11 query 1/5",
    ),
    Case(
        "What is the relationship between Acme Corp and Иван Петров?",
        "en",
        "en",
        "rv11 query 1/5",
    ),
    Case(
        "What is the relationship between Acme Corp and Иван Петров?",
        "en",
        "ru",
        "rv11 query 1/5",
    ),
    Case("How is Иван Петров related to Acme Corp?", "en", "en", "rv11 query 1/5"),
    Case("How is Иван Петров related to Acme Corp?", "en", "ru", "rv11 query 1/5"),
    Case("Where does Иван Петров ship to?", "en", "en", "rv11 query 1/5"),
    Case("Where does Иван Петров ship to?", "en", "ru", "rv11 query 1/5"),
    Case("Who is the CEO of Иван Петров?", "en", "en", "rv11 query 1/5"),
    Case("Who is the CEO of Иван Петров?", "en", "ru", "rv11 query 1/5"),
    Case("Has Acme Corp ever audited Иван Петров?", "en", "en", "rv11 query 1/5"),
    Case("Has Acme Corp ever audited Иван Петров?", "en", "ru", "rv11 query 1/5"),
    Case("Compare Acme Corp with Иван Петров", "en", "en", "rv11 query 1/5"),
    Case("Compare Acme Corp with Иван Петров", "en", "ru", "rv11 query 1/5"),
    Case(
        "Welche Verträge hat Orion Labs mit 한빛전자 geschlossen?",
        "de",
        "de",
        "rv11 query 1",
    ),
    Case("Seit wann liefert 한빛전자 an Orion Labs?", "de", "de", "rv11 query 1"),
    Case("Combien de fournisseurs a 한빛전자 ?", "fr", "fr", "rv11 query 1"),
    Case("Quel est le chiffre d'affaires de 한빛전자 ?", "fr", "fr", "rv11 query 1"),
    Case("Pourquoi Orion Labs a-t-il quitté 한빛전자 ?", "fr", "fr", "rv11 query 1"),
    Case(
        "¿Por qué Orion Labs dejó a 한빛전자?",
        "es",
        "es",
        "rv11 query 1",
        Tradeoff("ko", TITLE_RUN),
    ),
    Case("Quantos fornecedores tem 한빛전자?", "pt", "pt", "rv11 query 1"),
    Case("Quanti fornitori ha 한빛전자?", "it", "it", "rv11 query 1"),
    Case("Ai là giám đốc của 한빛전자?", "vi", "vi", "rv11 query 1"),
    Case("Orion Labs đã ký hợp đồng với 한빛전자 khi nào?", "vi", "vi", "rv11 query 1"),
    Case("Wie viele Lieferanten hat 株式会社アクメ?", "de", "de", "rv11 query 1"),
    Case("Wer ist der Geschäftsführer von 株式会社アクメ?", "de", "de", "rv11 query 1"),
    Case(
        "Welche Verträge hat Orion Labs mit 株式会社アクメ geschlossen?",
        "de",
        "de",
        "rv11 query 1",
    ),
    Case("Seit wann liefert 株式会社アクメ an Orion Labs?", "de", "de", "rv11 query 1"),
    Case("Combien de fournisseurs a 株式会社アクメ ?", "fr", "fr", "rv11 query 1"),
    Case(
        "Quel est le chiffre d'affaires de 株式会社アクメ ?", "fr", "fr", "rv11 query 1"
    ),
    Case(
        "Pourquoi Orion Labs a-t-il quitté 株式会社アクメ ?", "fr", "fr", "rv11 query 1"
    ),
    Case("¿Cuántos proveedores tiene 株式会社アクメ?", "es", "es", "rv11 query 1"),
    Case(
        "¿Por qué Orion Labs dejó a 株式会社アクメ?",
        "es",
        "es",
        "rv11 query 1",
        Tradeoff("ja", TITLE_RUN),
    ),
    Case("¿Quién dirige 株式会社アクメ?", "es", "es", "rv11 query 1"),
    Case("Quantos fornecedores tem 株式会社アクメ?", "pt", "pt", "rv11 query 1"),
    Case("Quanti fornitori ha 株式会社アクメ?", "it", "it", "rv11 query 1"),
    Case("Ai là giám đốc của 株式会社アクメ?", "vi", "vi", "rv11 query 1"),
    Case(
        "Orion Labs đã ký hợp đồng với 株式会社アクメ khi nào?",
        "vi",
        "vi",
        "rv11 query 1",
    ),
    Case("Wie viele Lieferanten hat 阿克米集团?", "de", "de", "rv11 query 1"),
    Case("Wer ist der Geschäftsführer von 阿克米集团?", "de", "de", "rv11 query 1"),
    Case(
        "Welche Verträge hat Orion Labs mit 阿克米集团 geschlossen?",
        "de",
        "de",
        "rv11 query 1",
    ),
    Case("Seit wann liefert 阿克米集团 an Orion Labs?", "de", "de", "rv11 query 1"),
    Case("Combien de fournisseurs a 阿克米集团 ?", "fr", "fr", "rv11 query 1"),
    Case("Quel est le chiffre d'affaires de 阿克米集团 ?", "fr", "fr", "rv11 query 1"),
    Case("Pourquoi Orion Labs a-t-il quitté 阿克米集团 ?", "fr", "fr", "rv11 query 1"),
    Case("¿Cuántos proveedores tiene 阿克米集团?", "es", "es", "rv11 query 1"),
    Case(
        "¿Por qué Orion Labs dejó a 阿克米集团?",
        "es",
        "es",
        "rv11 query 1",
        Tradeoff("zh", TITLE_RUN),
    ),
    Case("¿Quién dirige 阿克米集团?", "es", "es", "rv11 query 1"),
    Case("Quantos fornecedores tem 阿克米集团?", "pt", "pt", "rv11 query 1"),
    Case("Quanti fornitori ha 阿克米集团?", "it", "it", "rv11 query 1"),
    Case("Ai là giám đốc của 阿克米集团?", "vi", "vi", "rv11 query 1"),
    Case(
        "Orion Labs đã ký hợp đồng với 阿克米集团 khi nào?", "vi", "vi", "rv11 query 1"
    ),
    Case("Wie viele Lieferanten hat ООО Ромашка?", "de", "de", "rv11 query 1"),
    Case("Wer ist der Geschäftsführer von ООО Ромашка?", "de", "de", "rv11 query 1"),
    Case(
        "Welche Verträge hat Orion Labs mit ООО Ромашка geschlossen?",
        "de",
        "de",
        "rv11 query 1",
    ),
    Case("Seit wann liefert ООО Ромашка an Orion Labs?", "de", "de", "rv11 query 1"),
    Case("Combien de fournisseurs a ООО Ромашка ?", "fr", "fr", "rv11 query 1"),
    Case("Quel est le chiffre d'affaires de ООО Ромашка ?", "fr", "fr", "rv11 query 1"),
    Case("Pourquoi Orion Labs a-t-il quitté ООО Ромашка ?", "fr", "fr", "rv11 query 1"),
    Case("¿Cuántos proveedores tiene ООО Ромашка?", "es", "es", "rv11 query 1"),
    Case(
        "¿Por qué Orion Labs dejó a ООО Ромашка?",
        "es",
        "es",
        "rv11 query 1",
        Tradeoff("ru", TITLE_RUN),
    ),
    Case("¿Quién dirige ООО Ромашка?", "es", "es", "rv11 query 1"),
    Case("Quantos fornecedores tem ООО Ромашка?", "pt", "pt", "rv11 query 1"),
    Case("Quanti fornitori ha ООО Ромашка?", "it", "it", "rv11 query 1"),
    Case("Ai là giám đốc của ООО Ромашка?", "vi", "vi", "rv11 query 1"),
    Case(
        "Orion Labs đã ký hợp đồng với ООО Ромашка khi nào?", "vi", "vi", "rv11 query 1"
    ),
    Case("Why did Orion Labs drop ООО Ромашка?", "en", "en", "rv11 query 1"),
    Case(
        "Bank of America和The Walt Disney Company是什么关系？", "zh", "en", "rv10 probe"
    ),
    Case("Procter and Gamble的CEO是谁？", "zh", "en", "rv10 probe"),
    Case("University of Tokyo在哪里？", "zh", "en", "rv10 probe"),
    Case(
        "ما علاقة Bank of America بـ The Walt Disney Company؟", "ar", "en", "rv10 probe"
    ),
    Case(
        "Bank of America กับ The Home Depot เกี่ยวข้องกันอย่างไร",
        "th",
        "en",
        "rv10 probe",
    ),
    Case(
        "Bank of America와 The Walt Disney Company의 관계는?", "ko", "en", "rv10 probe"
    ),
    Case(
        "Bank of AmericaとThe Walt Disney Companyの関係は？", "ja", "en", "rv10 probe"
    ),
    Case("Microsoft Corporation和OpenAI是什么关系？", "zh", "en", "rv10 probe"),
    Case("ما علاقة Microsoft Corporation بـ OpenAI؟", "ar", "en", "rv10 probe"),
    Case(
        "Microsoft Corporation กับ OpenAI เกี่ยวข้องกันอย่างไร",
        "th",
        "en",
        "rv10 probe",
    ),
    Case("מה הקשר בין Microsoft Corporation ל-OpenAI?", "he", "en", "rv10 probe"),
    Case("Microsoft Corporation और OpenAI का क्या संबंध है?", "hi", "en", "rv10 probe"),
    Case(
        "Какова связь между Microsoft Corporation и OpenAI?", "ru", "en", "rv10 probe"
    ),
    Case("Microsoft Corporation и OpenAI?", "ru", "en", "rv10 probe"),
    Case("Microsoft Corporation ו-OpenAI?", "he", "en", "rv10 probe"),
    Case("Bank of America का CEO कौन है?", "hi", "en", "rv10 probe"),
    Case("Who is the CEO of Acme?", "en", "en", "rv10 probe"),
    Case("Acme CEO?", "en", "en", "rv10 probe"),
    Case("What does 株式会社アクメ make?", "en", "en", "rv10 probe"),
    Case("Who founded 한빛물산?", "en", "en", "rv10 probe"),
    Case("Who founded Société Générale?", "en", "en", "rv10 probe"),
    Case("What is Café de Flore?", "en", "en", "rv10 probe"),
    Case("How many units did Orion Labs reject?", "en", "en", "rv10 probe"),
    Case("Combien d'unités Orion Labs a-t-il rejetées ?", "fr", "en", "rv10 probe"),
    Case("Qui est le PDG d'Acme ?", "fr", "en", "rv10 probe"),
    Case("Le PDG ?", "fr", "en", "rv10 probe", Tradeoff("en", NO_WORD)),
    Case(
        "Quel est le chiffre d'affaires de la Banca d'Italia ?",
        "fr",
        "en",
        "rv10 probe",
    ),
    Case("Chi è l'amministratore delegato di Acme?", "it", "en", "rv10 probe"),
    Case("Qual è il fatturato della Société Générale?", "it", "en", "rv10 probe"),
    Case("Dov'è il deposito?", "it", "en", "rv10 probe"),
    Case("¿Quién es el director de Acme?", "es", "en", "rv10 probe"),
    Case("¿Cuántos proveedores tiene Acme?", "es", "en", "rv10 probe"),
    Case("Quem é o diretor da Acme?", "pt", "en", "rv10 probe"),
    Case("Quantos fornecedores a Acme tem?", "pt", "en", "rv10 probe"),
    Case("Wer ist der Geschäftsführer von Acme?", "de", "en", "rv10 probe"),
    Case("Wie viele Lieferanten hat Acme?", "de", "en", "rv10 probe"),
    Case("Ai là giám đốc của Acme?", "vi", "en", "rv10 probe"),
    Case("Acme có bao nhiêu nhà cung cấp?", "vi", "en", "rv10 probe"),
    Case("애크미 로보틱스는 누구와 계약했나?", "ko", "en", "rv10 probe"),
    Case("Acme Robotics Inc.의 CEO는?", "ko", "en", "rv10 probe"),
    Case("アクメの社長は誰？", "ja", "en", "rv10 probe"),
    Case("東京本社の所在地", "ja", "en", "rv10 probe"),
    Case("阿克米的首席执行官是谁？", "zh", "en", "rv10 probe"),
    Case("Is Acme's CEO Kim Min-jun?", "en", "en", "rv10 probe"),
    Case(
        "Was ist Acme? asked the CEO",
        "en",
        "en",
        "rv10 probe",
        Tradeoff("de", QUOTED_SENTENCE),
    ),
    Case("pemasok Acme siapa?", "en", "en", "rv10 probe"),
    Case("Wie is de CEO van Acme?", "en", "en", "rv10 probe"),
    Case("Кто такой Ёжиков?", "ru", "en", "rv10 probe"),
    Case("Hanbit Electronics and Orion Electronics 비교", "ko", "en", "rv10 probe"),
    Case("What is 계약 조건 기간 요약?", "ko", "en", "rv12 fix (runs)"),
    Case("Has Acme Corp ever audited 한빛물산?", "en", "en", "rv11 query 1/5"),
    # A shouted text reads its words lowercased (rv13 query 1).
    Case("¿QUIÉN FIRMÓ EL CONTRATO?", "es", "en", "rv13 query 1"),
    Case("¿QUIÉN FIRMÓ EL CONTRATO?", "es", "es", "rv13 query 1"),
    Case("WER HAT DEN VERTRAG UNTERSCHRIEBEN?", "de", "en", "rv13 query 1"),
    Case("QUI A SIGNÉ LE CONTRAT ?", "fr", "en", "rv13 query 1"),
    Case("CHI HA FIRMATO IL CONTRATTO?", "it", "en", "rv13 query 1"),
    Case("QUEM ASSINOU O CONTRATO?", "pt", "en", "rv13 query 1"),
    Case("AI LÀ NGƯỜI KÝ HỢP ĐỒNG?", "vi", "en", "rv13 query 1"),
    Case("WHAT IS THE PENALTY CLAUSE?", "en", "en", "rv13 query 1"),
    Case("WHO SIGNED THE CONTRACT?", "en", "ko", "rv13 query 1"),
    Case("Is the OS supported on ARM?", "en", "ko", "rv13 query 1"),
    Case("AI ethics guide", "en", "ko", "rv13 query 1"),
    Case("ES index mapping", "en", "ko", "rv13 query 1"),
    Case("DO droplet pricing", "en", "en", "rv13 query 1"),
    Case("EST to KST conversion", "en", "en", "rv13 query 1"),
    # The parts of a URL, an email, a path or a dotted name are no
    # function words (rv13 query 3).
    Case("https://example.com 요약", "ko", "ko", "rv13 query 3"),
    Case("example.com 접속 안 됨", "ko", "ko", "rv13 query 3"),
    Case("www.example.com 접속 오류", "ko", "ko", "rv13 query 3"),
    Case("admin@example.com 계정 잠김", "ko", "ko", "rv13 query 3"),
    Case("com.example.app 패키지 오류", "ko", "ko", "rv13 query 3"),
    Case("example.com に接続できない", "ja", "ja", "rv13 query 3"),
    Case("admin@example.com のパスワード", "ja", "ja", "rv13 query 3"),
    Case("https://example.com/docs を要約して", "ja", "ja", "rv13 query 3"),
    Case("support@example.com への問い合わせ方法", "ja", "ja", "rv13 query 3"),
    Case("example.com 无法访问", "zh", "zh", "rv13 query 3"),
    Case("admin@example.com 密码重置", "zh", "zh", "rv13 query 3"),
    Case("https://example.com/docs 页面摘要", "zh", "zh", "rv13 query 3"),
    Case("support@example.com 联系方式", "zh", "zh", "rv13 query 3"),
    Case("example.com.br 접속", "ko", "ko", "rv13 query 3"),
    Case("example.de 접속 불가", "ko", "ko", "rv13 query 3"),
    Case("example.es 사이트", "ko", "ko", "rv13 query 3"),
    Case("example.it 도메인", "ko", "ko", "rv13 query 3"),
    Case("http://example.com/do 경로 오류", "ko", "ko", "rv13 query 3"),
    Case("/usr/local/bin/the 경로", "ko", "ko", "rv13 query 3"),
    Case("C:\\Users\\the 폴더", "ko", "ko", "rv13 query 3"),
    Case("my_the_var 변수", "ko", "ko", "rv13 query 3"),
    Case("NullPointerException at com.example.Main 원인", "ko", "ko", "rv13 query 3"),
    Case("Не открывается example.com", "ru", "ru", "rv13 query 3"),
    Case("لا يفتح example.com", "ar", "ar", "rv13 query 3"),
    Case("Why does example.com.br time out?", "en", "en", "rv13 query 3"),
    Case("Where is the README of github.com/acme/tool?", "en", "en", "rv13 query 3"),
    Case("¿Por qué falla example.com?", "es", "es", "rv13 query 3"),
    Case("o arquivo config.do não carrega", "pt", "pt", "rv13 query 3"),
    Case("file.per 열기", "ko", "ko", "rv13 query 3"),
    Case("app.es 번역 파일", "ko", "ko", "rv13 query 3"),
    Case("app.cho 확장자", "ko", "ko", "rv13 query 3"),
    Case("node.js 설치", "ko", "ko", "rv13 query 3"),
    Case("Vue.js와 React 비교", "ko", "ko", "rv13 query 3"),
    # rv14 query (detection): shouted text, acronyms in another script, URLs and
    # joiners, Spanish and Portuguese words.
    Case("WO IST DAS LAGER DER FIRMA?", "de", "en", "rv14 query"),
    Case("WARUM WURDE DIE LIEFERUNG STORNIERT?", "de", "en", "rv14 query"),
    Case("¿CUÁNTOS PROVEEDORES TIENE LA EMPRESA?", "es", "en", "rv14 query"),
    Case("¿DÓNDE ESTÁ LA OFICINA PRINCIPAL?", "es", "en", "rv14 query"),
    Case("POURQUOI LA LIVRAISON EST-ELLE EN RETARD ?", "fr", "en", "rv14 query"),
    Case("OÙ SE TROUVE LE SIÈGE SOCIAL ?", "fr", "en", "rv14 query"),
    Case("DOVE SI TROVA IL MAGAZZINO PRINCIPALE?", "it", "en", "rv14 query"),
    Case("PERCHÉ LA CONSEGNA È IN RITARDO?", "it", "en", "rv14 query"),
    Case("ONDE FICA O ARMAZÉM PRINCIPAL?", "pt", "en", "rv14 query"),
    Case("QUANTOS FORNECEDORES TEM A EMPRESA?", "pt", "en", "rv14 query"),
    Case(
        "TẠI SAO LÔ HÀNG BỊ CHẬM?",
        "vi",
        "en",
        "rv14 query",
        Tradeoff("en", NO_LISTED_WORD),
    ),
    Case("CÔNG TY CÓ BAO NHIÊU NHÀ CUNG CẤP?", "vi", "en", "rv14 query"),
    Case("ГДЕ НАХОДИТСЯ ГЛАВНЫЙ СКЛАД?", "ru", "en", "rv14 query"),
    Case("ПОЧЕМУ ЗАДЕРЖАЛИ ПОСТАВКУ?", "ru", "en", "rv14 query"),
    Case("WHAT ARE THE PAYMENT TERMS OF THE CONTRACT?", "en", "en", "rv14 query"),
    Case("ΠΟΙΟΣ ΥΠΕΓΡΑΨΕ ΤΗ ΣΥΜΒΑΣΗ;", "en", "en", "rv14 query"),
    Case("WHO SIGNED THE SUPPLY CONTRACT?", "en", "ko", "rv14 query"),
    Case("WHERE IS THE MAIN WAREHOUSE?", "en", "ko", "rv14 query"),
    Case("HOW MANY VENDORS DO WE HAVE?", "en", "de", "rv14 query"),
    Case("QUIÉN ES EL DIRECTOR DE LA EMPRESA?", "es", "de", "rv14 query"),
    Case("¿QUIÉN FIRMÓ?", "es", "en", "rv14 query", Tradeoff("en", SHOUTED)),
    Case("WER UNTERSCHRIEB?", "de", "en", "rv14 query", Tradeoff("en", SHOUTED)),
    Case("POURQUOI PAS?", "fr", "en", "rv14 query", Tradeoff("en", SHOUTED)),
    Case("PERCHÉ NO?", "it", "en", "rv14 query", Tradeoff("en", SHOUTED)),
    Case("ONDE FICA?", "pt", "en", "rv14 query", Tradeoff("en", SHOUTED)),
    Case("ГДЕ СКЛАД?", "ru", "en", "rv14 query"),
    Case("WHO SIGNED?", "en", "de", "rv14 query", Tradeoff("de", SHOUTED)),
    Case("WHERE IS?", "en", "de", "rv14 query", Tradeoff("de", SHOUTED)),
    Case("QUI A SIGNÉ LE CONTRAT AVEC 株式会社アクメ ?", "fr", "en", "rv14 query"),
    Case("¿QUIÉN FIRMÓ EL CONTRATO CON 한빛전자?", "es", "en", "rv14 query"),
    Case("WER IST DER CHEF VON 東京物流?", "de", "en", "rv14 query"),
    Case("WHO IS THE CEO OF 株式会社アクメ?", "en", "en", "rv14 query"),
    Case("AS IS TO BE 프로세스 분석", "ko", "ko", "rv14 query"),
    Case("AS IS / TO BE 비교", "ko", "ko", "rv14 query"),
    Case("DE EN FR 번역 품질 비교", "ko", "ko", "rv14 query"),
    Case("EN JA ES 다국어 지원", "ko", "ko", "rv14 query"),
    Case("PT BR ES 현지화 일정", "ko", "ko", "rv14 query"),
    Case("US EU UK 규제 비교", "ko", "ko", "rv14 query"),
    Case("IT OT IS 보안 점검", "ko", "ko", "rv14 query"),
    Case("AWS EKS IAM 설정 방법", "ko", "ko", "rv14 query"),
    Case("CEO CFO CTO 역할", "ko", "ko", "rv14 query"),
    Case("ESG CSR IT 보고서", "ko", "ko", "rv14 query"),
    Case("NO GO 판단 기준 IT", "ko", "ko", "rv14 query"),
    Case("DO AND DONT 가이드", "ko", "ko", "rv14 query"),
    Case("AS IS TO BE 分析の進め方", "ja", "ja", "rv14 query"),
    Case("DE EN FR の翻訳品質", "ja", "ja", "rv14 query"),
    Case("IT OT IS の違い", "ja", "ja", "rv14 query"),
    Case("AWS EKS IAM の設定", "ja", "ja", "rv14 query"),
    Case("AS IS TO BE 流程分析", "zh", "zh", "rv14 query"),
    Case("DE EN FR 翻译质量", "zh", "zh", "rv14 query"),
    Case("IT OT IS 的区别", "zh", "zh", "rv14 query"),
    Case("AS IS TO BE анализ", "ru", "ru", "rv14 query"),
    Case("DE EN FR перевод", "ru", "ru", "rv14 query"),
    Case(
        "Comparar AS IS TO BE", "es", "en", "rv14 query", Tradeoff("en", NO_LISTED_WORD)
    ),
    Case("Was bedeutet AS IS TO BE?", "de", "en", "rv14 query"),
    Case("https://ejemplo.es/contacto 요약", "ko", "en", "rv14 query"),
    Case("https://example.de/die/der/das ページを要約", "ja", "en", "rv14 query"),
    Case("https://example.it/il-prezzo 摘要", "zh", "en", "rv14 query"),
    Case("info@empresa.com.br 연락처", "ko", "en", "rv14 query"),
    Case("contact@societe.fr に連絡", "ja", "en", "rv14 query"),
    Case("ventas@empresa.es 的联系人", "zh", "en", "rv14 query"),
    Case("C:\\Users\\the\\docs 경로", "ko", "en", "rv14 query"),
    Case("~/work/the/notes.md ファイル", "ja", "en", "rv14 query"),
    Case("/var/log/de/app.log 日志", "zh", "en", "rv14 query"),
    Case("os.path.join 사용법", "ko", "en", "rv14 query"),
    Case("std::vector の使い方", "ja", "en", "rv14 query"),
    Case("is_valid 함수 설명", "ko", "en", "rv14 query"),
    Case("the_value 变量", "zh", "en", "rv14 query"),
    Case("obj.is_empty() 메서드", "ko", "en", "rv14 query"),
    Case("com.example.de.App 클래스", "ko", "en", "rv14 query"),
    Case("git@github.com:org/the-repo.git 클론", "ko", "en", "rv14 query"),
    Case("s3://bucket/de/la/ruta 접근 오류", "ko", "en", "rv14 query"),
    Case(
        "https://пример.рф 요약", "ko", "en", "rv14 query", Tradeoff("ru", URL_LETTERS)
    ),
    Case("сайт пример.рф не открывается", "ru", "en", "rv14 query"),
    Case("https://example.com/docs のページは何ですか", "ja", "en", "rv14 query"),
    Case("Как открыть https://example.com/en/the-docs ?", "ru", "en", "rv14 query"),
    Case("Who owns example.es?", "en", "en", "rv14 query"),
    Case("¿Quién es el dueño de example.com?", "es", "en", "rv14 query"),
    Case("Qui gère contact@exemple.fr ?", "fr", "en", "rv14 query"),
    Case("Wer betreibt die Seite example.com?", "de", "en", "rv14 query"),
    Case("Chi gestisce il sito example.it?", "it", "en", "rv14 query"),
    Case("Quem administra o site example.com.br?", "pt", "en", "rv14 query"),
    Case("Ai quản lý trang example.vn?", "vi", "en", "rv14 query"),
    Case("Кто владеет доменом example.com?", "ru", "en", "rv14 query"),
    Case("What does os.path.join do?", "en", "en", "rv14 query"),
    Case("¿Qué hace la función os.path.join?", "es", "en", "rv14 query"),
    Case("Quem e/ou o que foi afetado?", "pt", "en", "rv14 query"),
    Case("¿Quién y/o qué falló?", "es", "en", "rv14 query"),
    Case("Wer und/oder was ist betroffen?", "de", "en", "rv14 query"),
    Case("Qui et/ou quoi est concerné ?", "fr", "en", "rv14 query"),
    Case("Chi e/o cosa è coinvolto?", "it", "en", "rv14 query"),
    Case("Frage:Wer hat den Vertrag unterschrieben?", "de", "en", "rv14 query"),
    Case("Pregunta:¿quién firmó?", "es", "en", "rv14 query"),
    Case("Question:qui a signé le contrat?", "fr", "en", "rv14 query"),
    Case("Domanda:chi ha firmato il contratto?", "it", "en", "rv14 query"),
    Case("Pergunta:quem assinou o contrato?", "pt", "en", "rv14 query"),
    Case("Wer hat unterschrieben.Wo ist das Lager?", "de", "en", "rv14 query"),
    Case("¿Quién firmó?¿Dónde está?", "es", "en", "rv14 query"),
    Case("Quem assinou/aprovou o contrato?", "pt", "en", "rv14 query"),
    Case("Wer hat den Vertrag unterschrieben/genehmigt?", "de", "en", "rv14 query"),
    Case("Wer ist der Chef?Wo ist das Lager?", "de", "en", "rv14 query"),
    Case("Who signed and/or approved?", "en", "de", "rv14 query"),
    Case("Who is the owner/the operator?", "en", "de", "rv14 query"),
    Case("Q:who signed the deal?", "en", "de", "rv14 query"),
    Case("Como funciona el sistema?", "es", "en", "rv14 query"),
    Case("Como puedo cancelar el pedido?", "es", "en", "rv14 query"),
    Case("Como configurar la cuenta", "es", "en", "rv14 query"),
    Case("Tan grande como Acme", "es", "en", "rv14 query", Tradeoff("en", SHARED_TIE)),
    Case("Como se calcula el precio?", "es", "en", "rv14 query"),
    Case("¿Como se firma un contrato?", "es", "en", "rv14 query"),
    Case("Como esta el proyecto", "es", "en", "rv14 query"),
    Case("Como funciona o sistema?", "pt", "en", "rv14 query"),
    Case("Como posso cancelar o pedido?", "pt", "en", "rv14 query"),
    Case("Como se calcula o preço?", "pt", "en", "rv14 query"),
    Case("Como funciona?", "es", "es", "rv14 query"),
    Case("Como se hace?", "es", "es", "rv14 query"),
    Case("Quanto tempo ci vuole per la consegna?", "it", "en", "rv14 query"),
    Case("Quanto vale l'azienda?", "it", "en", "rv14 query"),
    Case("Quanto costa?", "it", "it", "rv14 query"),
    Case("Quanto dura?", "it", "it", "rv14 query"),
    Case(
        "Quanto custa a licença?", "pt", "en", "rv14 query", Tradeoff("it", SHARED_WORD)
    ),
    Case(
        "Quanto tempo leva a entrega?",
        "pt",
        "en",
        "rv14 query",
        Tradeoff("it", SHARED_WORD),
    ),
    Case("Quanto custa?", "pt", "pt", "rv14 query", Tradeoff("it", SHARED_WORD)),
    Case("Quanto vale?", "pt", "pt", "rv14 query", Tradeoff("it", SHARED_WORD)),
    # A name holds connectives, not a sentence's lowercase words: an English
    # sentence naming two companies and quoting a short CJK term read as one
    # name of eight words, its function words dropped, and so as the CJK
    # term's language (rv25 quality 5). On a Korean or Chinese index too.
    Case(
        "Acme Robotics signed the supply agreement with Globex Sensors in 東京",
        "en",
        "en",
        "rv25 quality 5",
    ),
    Case(
        "Acme Robotics signed the supply agreement with Globex Sensors in 東京",
        "en",
        "zh",
        "rv25 quality 5",
    ),
    Case(
        "Alice Chen approved the specification that Ravi Patel wrote for 애크미",
        "en",
        "en",
        "rv25 quality 5",
    ),
    Case(
        "Alice Chen approved the specification that Ravi Patel wrote for 애크미",
        "en",
        "ko",
        "rv25 quality 5",
    ),
    Case(
        "Umbra Freight delivers the lidar units to Kestrel Depot in 東京",
        "en",
        "ja",
        "rv25 quality 5",
    ),
    # A connective and an article still join a name.
    Case("Bank of the West와 Universidad de la República 비교", "ko", "en", "rv25"),
    Case("Museum of Modern Artの展示は？", "ja", "en", "rv25"),
    # A command's capitalised first word before an article opens no name,
    # and the article it governs is the sentence's word (rv26 algo-ret 1).
    Case(
        "List the Globex Sensors contracts signed in 東京",
        "en",
        "en",
        "rv26 algo-ret 1",
    ),
    Case(
        "List the Globex Sensors contracts signed in 東京",
        "en",
        "ko",
        "rv26 algo-ret 1",
    ),
    Case(
        "List the Globex Sensors contracts signed in 東京",
        "en",
        "ja",
        "rv26 algo-ret 1",
    ),
    Case(
        "List the Globex Sensors contracts signed in 東京",
        "en",
        "zh",
        "rv26 algo-ret 1",
    ),
    Case(
        "Summarize the Acme Robotics report on 東京 sales",
        "en",
        "en",
        "rv26 algo-ret 1",
    ),
    Case(
        "Summarize the Acme Robotics report on 東京 sales",
        "en",
        "ko",
        "rv26 algo-ret 1",
    ),
    Case(
        "Summarize the Acme Robotics report on 東京 sales",
        "en",
        "ja",
        "rv26 algo-ret 1",
    ),
    Case(
        "Summarize the Acme Robotics report on 東京 sales",
        "en",
        "zh",
        "rv26 algo-ret 1",
    ),
    Case(
        "Compare the Acme Robotics and Globex Sensors offers for 東京",
        "en",
        "en",
        "rv26 algo-ret 1",
    ),
    Case(
        "Compare the Acme Robotics and Globex Sensors offers for 東京",
        "en",
        "ko",
        "rv26 algo-ret 1",
    ),
    Case(
        "Compare the Acme Robotics and Globex Sensors offers for 東京",
        "en",
        "ja",
        "rv26 algo-ret 1",
    ),
    Case(
        "Compare the Acme Robotics and Globex Sensors offers for 東京",
        "en",
        "zh",
        "rv26 algo-ret 1",
    ),
    Case("Explain the Kestrel Depot 物流 process", "en", "en", "rv26 algo-ret 1"),
    Case("Explain the Kestrel Depot 物流 process", "en", "ko", "rv26 algo-ret 1"),
    Case("Explain the Kestrel Depot 物流 process", "en", "ja", "rv26 algo-ret 1"),
    Case("Explain the Kestrel Depot 物流 process", "en", "zh", "rv26 algo-ret 1"),
    Case("Describe the Umbra Freight 東京 route", "en", "en", "rv26 algo-ret 1"),
    Case("Describe the Umbra Freight 東京 route", "en", "ko", "rv26 algo-ret 1"),
    Case("Describe the Umbra Freight 東京 route", "en", "ja", "rv26 algo-ret 1"),
    Case("Describe the Umbra Freight 東京 route", "en", "zh", "rv26 algo-ret 1"),
    Case("Show the Acme Robotics orders for 서울", "en", "en", "rv26 algo-ret 1"),
    Case("Show the Acme Robotics orders for 서울", "en", "ko", "rv26 algo-ret 1"),
    Case("Show the Acme Robotics orders for 서울", "en", "ja", "rv26 algo-ret 1"),
    Case("Show the Acme Robotics orders for 서울", "en", "zh", "rv26 algo-ret 1"),
    # Without a word of the sentence after it, a command reads as a name
    # opening on a capital word and an article, as the controls do.
    Case(
        "Explain the Kestrel Depot 物流",
        "en",
        "en",
        "rv26 algo-ret 1",
        Tradeoff("zh", COMMAND_NAME),
    ),
    Case("Alexander the Great 의 업적은?", "ko", "en", "rv26 algo-ret 1"),
    Case("Jack the Ripper は誰？", "ja", "en", "rv26 algo-ret 1"),
    Case("Alexander the Great conquered 페르시아", "en", "ko", "rv26 algo-ret 1"),
    # Only a command's article is the sentence's word: an English phrase in
    # a Korean or Japanese frame keeps its article in the name, so
    # the frame's script decides on every index (rv27 algo-ret 1).
    *(
        Case(text, language, index, "rv27 algo-ret 1")
        for text, language in (
            ("Seller 의 liability under the Agreement 한도는?", "ko"),
            ("契約書の terms of the Agreement 条項を要約して", "ja"),
            ("with the Globex Sensors 계약 조건은?", "ko"),
            ("of the United Nations 계약 조건은?", "ko"),
            ("in the Asia Pacificの契約条件は？", "ja"),
        )
        for index in ("en", "ko", "ja", "zh")
    ),
    Case(
        "find the Umbra Freight orders for 서울",
        "en",
        "en",
        "rv27 algo-ret 1",
        Tradeoff("ko", LOWERCASE_COMMAND),
    ),
    # The command trade-off's other side: a capitalised noun, not a verb,
    # before the article (rv28 algo-ret).
    Case(
        "Kestrel the Group report 의 조건은?",
        "ko",
        "en",
        "rv28 algo-ret",
        Tradeoff("en", NOUN_LED_FRAGMENT),
    ),
    Case(
        "Warranty the Seller provides の条件は？",
        "ja",
        "en",
        "rv28 algo-ret",
        Tradeoff("en", NOUN_LED_FRAGMENT),
    ),
    # Told by words several of these languages write ("de", "que", "la").
    Case("quien firma por Acme", "es", "en", "shared words"),
    Case("Em que ano Tesla morreu?", "pt", "en", "shared words"),
    Case("Quando scade il contratto?", "it", "en", "shared words"),
    Case("Il en a livré un ?", "fr", "en", "shared words"),
    Case("In welchem Jahr starb Tesla?", "de", "en", "shared words"),
    Case("Đã ký hợp đồng chưa?", "vi", "en", "shared words"),
    # Not by one a language without a profile writes as often: Indonesian
    # "di" is no sign of Italian, nor Polish "na" and Czech "se" of Portuguese.
    Case("Di mana pemasok itu?", "en", "en", "a language without a profile"),
    Case("Ile dostaw jest na Śląsku?", "en", "en", "a language without a profile"),
    Case(
        "Kdy se podepsala smlouva a kdo ji podepsal?",
        "en",
        "en",
        "a language without a profile",
    ),
)


ROUTER: tuple[Case, ...] = (
    Case("local", "local", None, "rv12 query 3"),
    Case("Sure, here is my choice:\n\nlocal", "local", None, "rv12 query 3"),
    Case(
        "local\n\nAlternatives considered:\n- global\n- drift",
        None,
        None,
        "rv12 query 3",
    ),
    Case(
        "local\n\nWhy not the others?\nglobal\nToo broad.", None, None, "rv12 query 3"
    ),
    Case(
        "**local**\n\n| strategy | fit |\n|---|---|\n| local | high |\n| global | low |",
        "local",
        None,
        "rv12 query 3",
    ),
    Case("Strategy: local\nFallback: global", None, None, "rv12 query 3"),
    Case("local\nfallback: global", None, None, "rv12 query 3"),
    Case('{\n  "strategy": "local"\n}', "local", None, "rv12 query 3"),
    Case(
        '{\n  "strategy": "local",\n  "reason": "entity lookup"\n}',
        "local",
        None,
        "rv12 query 3",
    ),
    Case(
        '{\n  "strategy": "local",\n  "fallback": "global"\n}',
        "local",
        None,
        "rv12 query 3",
    ),
    Case('{"strategy": "local", "fallback": "global"}', "local", None, "rv12 query 3"),
    Case(
        '{\n  "strategy": "local",\n  "alternative": "global"\n}',
        "local",
        None,
        "rv12 query 3",
    ),
    Case(
        '{"strategy": "local", "alternative": "global"}', "local", None, "rv12 query 3"
    ),
    Case('```json\n{"strategy": "local"}\n```', "local", None, "rv12 query 3"),
    Case("<think>maybe global</think>\nlocal", "local", None, "rv12 query 3"),
    Case(
        "<think>\nglobal?\n</think>\n\nlocal\n\nglobal would also work but",
        "local",
        None,
        "rv12 query 3",
    ),
    Case("The best strategy is local.", None, None, "rv12 query 3"),
    Case("Answer: local\n\nNote: global", None, None, "rv12 query 3"),
    Case("local.\n\n(global is for corpus-wide themes)", "local", None, "rv12 query 3"),
    Case(
        "Option A: global\nOption B: local\n\nI pick: local", None, None, "rv12 query 3"
    ),
    Case(
        "Option A: global\nOption B: local\n\nI pick option B",
        None,
        None,
        "rv12 query 3",
    ),
    Case(
        "I would pick local over global.\n\nFinal answer:\nlocal",
        "local",
        None,
        "rv12 query 3",
    ),
    Case("Final answer: local\nConfidence: high", "local", None, "rv12 query 3"),
    Case("local\n- global: no\n- drift: no", "local", None, "rv12 query 3"),
    Case("1. local\n2. global", None, None, "rv12 query 3"),
    Case("Not global.\nlocal", "local", None, "rv12 query 3"),
    Case("global\n\nWait, actually:\nlocal", None, None, "rv12 query 3"),
    Case(
        "This is a simple factual lookup, so:\n\nlocal", "local", None, "rv11 query 2"
    ),
    Case("Sure! Here is a simple choice:\nlocal", "local", None, "rv11 query 2"),
    Case("Not global.", None, None, "rv11 query 2"),
    Case("None of these; local is best", None, None, "rv11 query 2"),
    Case("Sure, here is my answer:\n\nlocal", "local", None, "rv11 query 2"),
    Case("This is a simple factual lookup.", None, None, "rv11 query 2"),
    Case(
        "<think>The user asks about X, maybe global.</think>\nlocal",
        "local",
        None,
        "rv10 query 4",
    ),
    Case("**local**", "local", None, "rv10 query 4"),
    Case("Strategy: local", "local", None, "rv10 query 4"),
    Case("`local`\n", "local", None, "rv10 query 4"),
    Case("Local", "local", None, "rv10 query 4"),
    Case(
        "<think>unfinished reasoning about global vs local", None, None, "rv10 query 4"
    ),
    Case("local\n\nReason: entity lookup.", "local", None, "rv10 query 4"),
    Case('{"strategy": "local"}', "local", None, "rv10 query 4"),
    Case("戦略\uff1alocal", "local", None, "rv17 integration 3"),
    Case("策略\uff1aglobal", "global", None, "rv17 integration 3"),
    Case("Strategy\uff1alocal", "local", None, "rv17 integration 3"),
)

COVERS: tuple[Case, ...] = (
    Case("Nguyễn Văn An", True, "Nguyen Van An", "rv11 query 3"),
    Case("Đặng Văn Lâm", True, "Dang Van Lam", "rv11 query 3"),
    Case("Đỗ Hùng Dũng", True, "Do Hung Dung", "rv11 query 3"),
    Case("Łódź Logistics", True, "Lodz Logistics", "rv11 query 3"),
    Case("Yıldız Holding", True, "Yildiz Holding", "rv11 query 3"),
    Case(
        "Søren Kierkegaard Institut", True, "Soren Kierkegaard Institut", "rv11 query 3"
    ),
    Case("Peña Holdings", True, "Pena Holdings", "rv11 query 3"),
    Case("Guðmundsson Holdings", True, "Gudmundsson Holdings", "rv12 query low"),
    Case("İzmir Liman", True, "Izmir Liman", "rv12 query low"),
    Case("Izmir Liman", True, "İzmir Liman", "rv12 query low"),
    # Turkish capitals: the dotted "İ" folds to "i".
    Case("İZMİR LİMAN", True, "İzmir Liman", "#1277"),
    Case("ANKARA ÜNİVERSİTESİ", True, "Ankara Üniversitesi", "#1277"),
    Case("Acme Supplies", False, "Zorblax Supplies", "rv11 probe"),
    Case("टाटा मोटर्स", True, "टाटा", "rv23 algo-ret 2"),
    Case("टी-सीरीज़", False, "टाटा", "rv23 algo-ret 2"),
    Case("टीसीएस", False, "टाटा", "rv23 algo-ret 2"),
    Case("ธนาคารกรุงเทพ", True, "กรุงเทพ", "rv23 algo-ret 2"),
    Case("ธนาคารกสิกรไทย", False, "ธนาคารกรุงเทพ", "rv23 algo-ret 2"),
)

# Answer containment (``answer_contains``): ``text`` is the answer,
# ``gold`` the gold answer, ``context`` the answer language and
# ``expected`` the score.


# A corpus case's documents are its text split on this character.
DOCUMENT_BREAK = "\f"


def corpus_documents(case: Case) -> list[str]:
    """The documents of a corpus case (:data:`CORPORA`)."""
    return case.text.split(DOCUMENT_BREAK)


def _document(sentences: str) -> str:
    """A document of 2,000 characters, the most a corpus sample reads of
    each (``domain.languages.corpus.SAMPLE_CHARS``)."""
    return (sentences * (2000 // len(sentences) + 1))[:2000]


_ENGLISH_DOCUMENT = _document(
    "The Vendor ships the spare parts to the Buyer within thirty days of the "
    "order. If a delivery is late, the Buyer may claim a credit for each week "
    "of delay, and the Vendor must repair or replace any part that fails "
    "during the warranty period. "
)
_KOREAN_DOCUMENT = _document(
    "공급자는 주문일로부터 삼십 일 이내에 예비 부품을 구매자에게 납품한다. "
    "납품이 지연되면 구매자는 지연된 주마다 공제를 청구할 수 있으며, 공급자는 "
    "보증 기간 중 고장 난 부품을 수리하거나 교체해야 한다. "
)
_JAPANESE_DOCUMENT = _document(
    "供給者は注文日から三十日以内に予備部品を購入者に納品する。納品が遅れた場合、"
    "購入者は遅延した週ごとに控除を請求でき、供給者は保証期間中に故障した部品を"
    "修理または交換しなければならない。"
)

# Technical English with few function words: no Latin language decides.
_TERSE_ENGLISH_DOCUMENT = (
    "Acme Robotics Q3 report: revenue 12M USD, EBITDA 2M USD, headcount 120. "
    "Lidar unit shipments 4,000 units."
)
# English documents naming a file in another script: 8 Hangul (or Hebrew)
# letters among 62.
_QUOTING_KOREAN_NAME = (
    "Umbra Freight delivers lidar units to Kestrel Depot.\nFile '한글문서.txt'.\n"
)
_QUOTING_HEBREW_NAME = (
    "Umbra Freight delivers lidar units to Kestrel Depot.\nFile 'עברית-מסמך.txt'.\n"
)


def _corpus(*documents: tuple[str, int]) -> str:
    return DOCUMENT_BREAK.join(text for text, count in documents for _ in range(count))


# Mixed corpora (the first documents a corpus sample reads): the language
# most of the documents read as. Pooled, one Korean document's Hangul runs
# outweighed the English function words of four to six English ones
# (rv23 surfaces 2), so prompt tuning wrote source_language 'ko' for a
# corpus that is about 85% English.
CORPORA: tuple[Case, ...] = (
    Case(_corpus((_ENGLISH_DOCUMENT, 4), (_KOREAN_DOCUMENT, 1)), "en", None, "rv23"),
    Case(_corpus((_ENGLISH_DOCUMENT, 5), (_KOREAN_DOCUMENT, 1)), "en", None, "rv23"),
    Case(_corpus((_ENGLISH_DOCUMENT, 6), (_KOREAN_DOCUMENT, 1)), "en", None, "rv23"),
    Case(_corpus((_ENGLISH_DOCUMENT, 2), (_KOREAN_DOCUMENT, 1)), "en", None, "rv23"),
    Case(_corpus((_ENGLISH_DOCUMENT, 8), (_KOREAN_DOCUMENT, 1)), "en", None, "rv23"),
    Case(_corpus((_ENGLISH_DOCUMENT, 4), (_JAPANESE_DOCUMENT, 1)), "en", None, "rv23"),
    Case(_corpus((_KOREAN_DOCUMENT, 4), (_ENGLISH_DOCUMENT, 1)), "ko", None, "rv23"),
    Case(_corpus((_JAPANESE_DOCUMENT, 4), (_ENGLISH_DOCUMENT, 1)), "ja", None, "rv23"),
    # As many documents of each: no language holds most of them.
    Case(_corpus((_ENGLISH_DOCUMENT, 1), (_KOREAN_DOCUMENT, 1)), None, None, "rv23"),
    # ... unless the index language is one of those tied.
    Case(_corpus((_ENGLISH_DOCUMENT, 1), (_KOREAN_DOCUMENT, 1)), "ko", "ko", "rv23"),
    # A Latin-dominant document votes Latin even when its words decide no
    # language (terse technical English), and only for a language written in
    # its dominant script: six terse English documents and a Korean one read
    # as Korean, and an English document quoting a Korean or Hebrew file
    # name as Korean or Hebrew (rv24 quality 2).
    Case(
        _corpus((_TERSE_ENGLISH_DOCUMENT, 6), (_KOREAN_DOCUMENT, 1)), "en", "en", "rv24"
    ),
    Case(
        _corpus((_TERSE_ENGLISH_DOCUMENT, 6), (_KOREAN_DOCUMENT, 1)), None, None, "rv24"
    ),
    Case(_QUOTING_KOREAN_NAME, "en", "en", "rv24"),
    Case(_QUOTING_HEBREW_NAME, "en", "en", "rv24"),
    Case(_corpus((_QUOTING_KOREAN_NAME, 5), (_KOREAN_DOCUMENT, 1)), "en", "en", "rv24"),
    # A Korean document quoting English terms still votes Korean.
    Case(
        _corpus((_KOREAN_DOCUMENT, 3), (_TERSE_ENGLISH_DOCUMENT, 1)), "ko", "en", "rv24"
    ),
)

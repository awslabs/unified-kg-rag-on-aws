# 다국어 코퍼스

> 🇬🇧 English version: [multilingual.md](./multilingual.md)

한국어나 다른 언어, 또는 여러 언어로 된 코퍼스는 번역, 검색 분석기, 청크 크기에 맞게
언어를 지정해야 합니다. 내부 동작은 [설계 §8.3](../design/aws-integration.md#83-multilingual-processing)(영문)에
있습니다.

## 번역

코퍼스의 주 언어와 인덱싱할 대상 언어를 지정하세요.

```yaml
processing:
  translation:
    enabled: true
    source_language: "ko"
    target_language: "en"
    additional_target_languages: ["ja"]   # index additional languages too
```

`source_language == target_language`이고 추가 대상 언어가 없으면 `enabled: true`여도
번역 단계를 비용 없이 건너뜁니다. `enabled: false`이면 코퍼스를 원문 그대로 색인합니다.

**질의 번역.** 질의는 색인 언어(아래), 또는 `target_language`로 지정한 언어와 다른 언어로
쓰였을 때만 그 언어로 번역합니다. 영어 색인에 한국어로 질문하면 영어로 검색하고, ko→en으로
수집한 뒤 영어로 질문하면 번역 호출을 하지 않습니다. 질의 언어는 문자 체계로, 라틴 문자
언어끼리는 기능어로 판단하며, 이것으로 구분되지 않는 질의(이름이나 키워드:
"Acme Corp", "GPT-4o")는 색인 언어와 상관없이 쓰인 그대로 검색합니다.
어떤 언어 프로필도 쓰지 않는 문자로 쓴 질문(그리스어, 크메르어, 조지아어, 벵골어: 단어로는
언어를 알 수 없음)은 그 문자가 색인 언어의 문자가 아니면 다른 언어로 쓴 질문이므로 번역합니다.
영어 색인에서는 영어로 검색합니다.
언어 프로필이 없는 색인 언어(`sw`, `fa`: [분석기](#분석기)의 **다른 언어**)에서는 기능어로만
질의 언어를 판단하므로, 다른 문자로 쓴 질문(스와힐리어 색인의 한국어 질문 등)도 쓰인 그대로
검색합니다.
번역한 질문의 어휘(BM25) 검색은 질문 원문도 함께 검색하고, 문서마다 두 점수를 더합니다.
BM25는 단어가 일치해야 하므로 번역문만으로는 질문과 같은 언어로 쓰인 텍스트를 찾지
못합니다(기본값 `source_language: en`으로 원문 그대로 색인한 한국어 문서에 한국어로 질문한
경우). 번역문을 임베딩하는 벡터 검색은 언어가 달라도 맞힙니다. 쓰인 그대로 검색하는 질문은
이전과 같이 검색합니다.

**색인 언어는 하나입니다.** 번역을 켜면 `target_language`, 끄면 `source_language`로
색인하며 모든 구성 요소가 이 언어를 따릅니다. 추출, 글리닝, 설명 요약, 커뮤니티 보고서,
요약 트리를 이 언어로 쓰고, 텍스트 단위를 이 언어로 임베딩하며, 엔티티·관계·클레임·보고서
인덱스를 이 언어의 분석기로 분석합니다. 질의의 엔티티와 키워드, DRIFT와 iterative의 후속
질의, global 검색의 맵 포인트도 이 언어로 씁니다. 질의가 지정한 언어(`RAGInput.target_language`)는
질의 번역에만 쓰입니다. 텍스트 단위는 추가 대상 언어마다 `translated_text_<language>` 필드를 가져
어휘 검색이 이를 읽지만, 그래프 인덱스는 색인 언어로만 저장되기 때문입니다. 답변은 질의의 언어로
씁니다. 따라서 `enabled: false`이면
`target_language`는 번역 텍스트 필드의 매핑 외에는 영향이 없습니다.

**코퍼스 언어 지정.** `source_language`를 코퍼스 언어로 지정하고 무엇을 색인할지
정하세요. `enabled: false`이면 코퍼스를 원문 그대로 색인하고(다른 언어의 질의는 이 언어로
번역하되, 프로필이 없는 언어면 기능어로 판단되는 질의만 번역), `enabled: true`에 다른 `target_language`를 지정하면 다음 구축이 모든 문서를 대상 언어로
번역합니다(질의는 대상 언어로 검색). `source_language`만 바꾸면 번역이 기본값대로 켜져 있고
대상 언어가 `en`이므로 다음 구축이 한국어 코퍼스를 영어로 번역합니다. 질의도 같은 설정을
읽으므로 네임스페이스는 구축할 때의 번역 설정으로 질의하세요. 그렇지 않으면 질문이 색인된
텍스트와 다른 언어로 번역되어 질문 원문의 단어만 그 텍스트와 어휘 검색으로 일치합니다. 제3의
언어로 된 텍스트와 엔티티·관계·보고서 인덱스는 번역문으로만 맞힙니다. 한국어·일본어·중국어
문서 각 150건을 기본값 `source_language: en`으로 원문 그대로 색인해 측정한 결과, 문서와 같은
언어의 질문에서 어휘 검색 hit@5는 번역문만 검색했을 때 0.20~0.32였고(하이브리드 검색은 벡터
검색만 쓸 때보다 나아지지 않음), 질문 원문을 함께 검색하면 1.00으로 언어를 지정하고
`enabled: false`로 색인했을 때와 같습니다.
로딩 단계의 WARNING(아래)이 두 설정을 모두 알려 줍니다.

**여러 언어.** 네임스페이스의 색인 언어는 하나입니다. 여러 언어로 된 코퍼스는 언어마다
네임스페이스를 하나씩 두고 각각 자기 `source_language`와 `enabled: false`로 구축·질의하거나,
대상 언어 하나로 번역해 색인하세요.

**실패.** 번역에 실패한 텍스트 단위는 원문 언어로 추출합니다. 대상 언어 하나의 호출
전체가 실패하면 `processing.ignore_errors: true`가 아닌 한 단계가 실패합니다. 증분
실행은 `failed_units`의 문서를 실패로 기록하므로 다음 실행이 다시 시도합니다.

**저장된 번역.** 텍스트 단위의 번역은 텍스트와 번역 설정을 키로, 모든 언어를 한 레코드에
저장하므로 재설정이나 문서 수정은 새 텍스트만 번역합니다. `additional_target_languages`(또는
원문 언어, 번역 모델, 번역 프롬프트)를 바꾸면 모든 레코드의 키가 바뀝니다. 다음 구축은 모든
단위를 나열한 모든 언어로 다시 번역하고, 대상 언어 번역이 달라진 단위는 다시 추출합니다. 어떤
단위도 더는 갖지 않는 텍스트의 레코드는 다음 전체 구축(`indexing.reset: true`)이 지우며,
증분 실행은 그대로 둡니다.

## 분석기

- **분석기**는 `indexing.opensearch.language_analyzers`에서 정합니다. 언어 프로필이 있는
  언어는 모두 기본값이 있습니다. `ar: arabic`, `de: german`, `en: english`,
  `es: spanish`, `fr: french`, `hi: hindi`, `it: italian`, `pt: portuguese`,
  `ru: russian`, `th: thai`는 OpenSearch 언어 분석기(불용어 제거와 어간 추출, 태국어는
  사전 기반 단어 분할), `ja: cjk`와 `zh: cjk`는 겹치는 두 글자 단위(플러그인 불필요,
  "首都"가 "日本の首都は" 안에서 맞음), `ko: nori`이며, `he: standard`와
  `vi: standard`는 OpenSearch에 히브리어·베트남어 기본 분석기가 없어서입니다(플러그인
  분석기를 대신 지정할 수 있음). 단어 사이에 공백을 쓰지 않는 라오어, 크메르어, 미얀마어(`lo`, `km`,
  `my`)는 인덱서가 `analysis-icu` 플러그인의 `icu_tokenizer`(사전 기반 단어 분할, 모든 Amazon
  OpenSearch Service 도메인에 포함)로 정의하는 `icu_words`를 씁니다. `standard`는 이 문자들의 연속
  문자열 전체를 토큰 하나로 두어 그 안의 단어가 어휘 검색에 걸리지 않았습니다(FLORES-200 dev에서
  질의 단어가 든 문서를 찾은 재현율이 `standard` 0.04-0.14, `icu_tokenizer` 0.33-0.50). 플러그인이
  없는 클러스터에서는 이 언어들도 `default_analyzer`를 쓰고(WARNING 한 번), 이전에 만든 인덱스는
  기존 분석기를 유지하며 리셋(`indexing.reset: true`)하면 `icu_words`로 다시 만듭니다. 내장 엔진은
  태국어처럼 이 연속 문자열을 두 글자 단위로 나눕니다. 항목이 없는 언어는 `default_analyzer`를 씁니다.
  Amazon OpenSearch Service는 엔진 버전별 분석 플러그인을 안내합니다
  ([Plugins by engine version](https://docs.aws.amazon.com/opensearch-service/latest/developerguide/supported-plugins.html),
  2026-12-14 확인). **Hebrew Analysis**(OpenSearch 2.11 이상), **Vietnamese Analysis**,
  **Ukrainian Analysis**, **Stempel Polish Analysis**가 있고 **ICU Analysis**는 모든 도메인에
  포함됩니다. 선택형(optional) 플러그인은 `ZIP-PLUGIN` 패키지이므로 먼저 도메인에 연결하고(콘솔의
  **Packages** 페이지나 `AssociatePackage` API,
  [Importing and managing packages](https://docs.aws.amazon.com/opensearch-service/latest/developerguide/custom-packages.html),
  2026-12-14 확인) `GET _cat/plugins?v`로 확인한 뒤, 플러그인이 등록하는 분석기 이름(플러그인 문서에
  나옴)을 `language_analyzers`에 지정합니다(예: `he: <플러그인의 분석기>`). 다른 분석기 변경과 같이
  `indexing.reset: true` 실행이 한 번 필요합니다.
  `backend: local`의 내장 엔진은 어간 추출 언어를 Snowball(`[local]` extra)로, 아랍어·힌디어·페르시아어는
  OpenSearch 분석기가 쓰는 Lucene 필터를 옮긴 구현으로 처리하고("الأرض"가 "والأرض"를, "चंद्रमा"가 "चन्द्रमा"를
  두 엔진에서 모두 찾음) 태국어 연속 문자열을 두 글자 단위로 나누며, 불용어는 OpenSearch와 같은 체인을 따르는
  `english`와 `cjk`에서만 뺍니다(`cjk`와 `cjk_script_split`은 전각 라틴 문자와 반각 가나도 OpenSearch처럼
  바꿔서 "ＡＢＣ"가 "abc"와 맞음). 청크 `text`는 `source_language`로, 그래프 인덱스는 색인 언어로
  분석하므로 번역하지 않더라도 코퍼스 언어로 지정하세요. `source_language: en`이면 한국어
  코퍼스가 조사가 붙은 단어("홍길동으로부터")를 토큰 하나로 둡니다. 바꾸면 매핑이
  바뀌므로 `indexing.reset: true`로 한 번 실행할 때까지 증분 실행이
  `was built for other language settings`로 멈춥니다. 문서 로딩 단계는 코퍼스 표본(문서 20개의
  앞 2,000자. 새 문서와 바뀐 문서만 읽는 증분 실행은 바뀌지 않은 문서를 저장된 텍스트에서
  가져오며, 두 부분은 코퍼스에서 차지하는 비율만큼 뽑습니다)을 보고, 표본이 설정과 맞지 않으면
  `processing.translation.source_language`(와 위의 `enabled`)를 지목하는 WARNING을 남깁니다. 표본이 다른
  언어로 읽히면(그 언어 코드를 제안) 경고하고, 설정한 언어의 문자로 된 텍스트가 적어도
  경고합니다(표본이 여전히 그 언어로 읽히면 경고하지 않습니다). 각 문서는 텍스트 대부분이
  속한 문자 체계(글자가 담는 토큰 수로 잽니다. 한글 음절 하나가 라틴 문자 하나보다 무겁습니다)에
  먼저 투표하고, 그 문자 체계의 언어에만 투표합니다. 그래서 한국어 파일 이름을 인용하거나
  언어를 가리기에 너무 짧은 영어 문서도 영어(라틴 문자) 문서입니다. 표본의 언어는 문서
  대다수가 속한 문자 체계의 언어이므로, 영어 문서 사이의 한국어 문서 하나로 표본이
  한국어가 되지는 않습니다. 같은 문자 체계의 언어는 기능어로 구별하며, 실행은 계속됩니다.
- **유니코드.** 텍스트와 질의는 NFC로 정규화하므로 분해형 한글(NFD)도 조합형과 맞습니다. 질의는
  어휘 검색과 임베딩 모두에서 안에 든 보이지 않는 서식 문자(웹 페이지에서 붙여 넣은 폭 없는 공백이나
  소프트 하이픈, 방향 표시. 페르시아어와 인도계 단어를 쓰는 폭 없는 결합자는 남김)를 빼고, 전각 ASCII,
  반각 가타카나, 전각 공백은 CJK 분석기처럼 보통 너비로 바꿔 검색합니다. "ＡＷＳ"는 "AWS"와 같은 결과를
  찾습니다. 문서는 쓰인 그대로 색인하므로 문서 단어 안의 소프트 하이픈은 그 단어를 그냥 입력한 질의와
  여전히 맞지 않게 합니다.
- **다른 언어.** `source_language`와 `target_language`에는 언어 프로필이 있는 코드(`ar`,
  `de`, `en`, `es`, `fr`, `he`, `hi`, `it`, `ja`, `ko`, `pt`, `ru`, `th`, `vi`, `zh`)나
  다른 BCP-47 언어 코드(`sw`, `fa`, 지역은 버림: `pt-BR`은 `pt`)를 쓸 수 있습니다.
  프로필이 없는 코드는 WARNING을 한 번 남기고 기본값을 씁니다. 분석기는 OpenSearch에 그
  언어의 내장 분석기가 있으면 그것(`nl`: `dutch`, `sv`: `swedish`, `tr`: `turkish` 등,
  기본 `language_analyzers`에 있음), 없으면 `default_analyzer`이고, 거절 응답은 영어,
  프롬프트는 언어를 코드로 부릅니다. 이런 코드는 문자 체계도 알 수 없으므로 텍스트의 문자로는
  언어를 판단하지 않습니다. `fa`로 설정한 페르시아어 코퍼스를 아랍 문자 텍스트라고 경고하지 않고,
  페르시아어 인덱스에서 페르시아어 질문을 아랍어로(`uk` 인덱스에서 우크라이나어 질문을 러시아어로)
  읽지 않으며 질문을 그대로 검색합니다. 이때 질문이나 코퍼스의 언어는 기능어로만 판단합니다(`fa`로
  설정한 영어 코퍼스는 경고합니다). 인덱스 언어와 다른 문자로 쓴 질문(페르시아어 인덱스의 러시아어
  질문 등)도 번역하지 않고 검색합니다. 이때 어휘 검색은 질문과 같은 언어로 쓰인 단어만 맞히고,
  언어가 달라도 맞히는 것은 벡터 검색뿐입니다. `nn`(뉘노르스크)은 `norwegian`을 쓰는데, 이 분석기의
  어간 추출과 불용어는 보크몰 기준입니다. 기본값에 언어가 들어가기 전에 만든 인덱스는 필드를
  만들 때 쓴 `default_analyzer`를 `indexing.reset: true` 실행 전까지 유지합니다(실행마다
  WARNING 한 번). `language_analyzers`를 직접 설정했더라도(CDK 스택은 `ko`를 설정) 그 언어에
  기본값과 같은 분석기를 주면 마찬가지입니다(필드마다 그 필드가 담은 언어로 판단). 언어에 다른 분석기를 주면 그 값을 따르며, 다르게 만든
  필드가 있으면 실행이 멈춥니다. 내장 어간 추출기가 어근을 놓칠 수도 있습니다. Amazon OpenSearch Service
  도메인(OpenSearch 2.19)의 `indonesian`은 "pemasok"를 "asok"로, "mengirimkan"을 "irim"으로
  줄였지만 어근 "pasok"와 "kirim"은 그대로 두어, 어근으로 질의하면 문서를 찾지 못했습니다(Lucene의
  인도네시아어 어간 추출기는 비음 접두사를 복원하지 않음). 벡터 검색과 그래프 검색은 그대로 찾습니다.
  프로필
  (`unified_kg_rag/domain/languages/profiles/`)은 모듈 하나로, 언어 이름, 문자 체계,
  분석기, 거절 응답, 답변을 읽는 데 쓰는 단어를 담습니다.
- **분석기는 클러스터에 있어야** 하며, 없으면 인덱싱 단계가
  `the cluster has no analyzer '<name>'`로 실패합니다. `nori`는 `analysis-nori`
  플러그인에서 오는데, [로컬 OpenSearch 컨테이너](./local-mode.md#local-stores-in-containers)(영문)에는 있고
  Amazon OpenSearch Service 도메인은 Nori 패키지를 연결해야 갖습니다(블루/그린 배포). 그래서
  [CDK 배포](../../iac/README.md)는 `ko`를 플러그인이 필요 없는 `cjk_script_split`에
  매핑합니다. 인덱서가 각 인덱스에 OpenSearch 기본 구성 요소로 정의하는 분석기로,
  `cjk` 분석기(문자 바이그램)에 한글과 붙어 쓴 라틴 문자·숫자를 나누는 단계를 더한
  것입니다. `cjk`는 "AWS를"을 토큰 하나(`aws를`)로 남겨서 "S3"나 한국어 단어와 함께 쓴
  "AWS"로 검색하면 조사가 붙은 한국어 문서를 어휘 검색으로 찾지 못했고,
  `cjk_script_split`은 `nori`와 내장 엔진처럼 `aws`, `를`로 나눕니다. 일본어와 중국어는 나눌 필요가 없습니다(`cjk`가 이미 라틴 문자·숫자를
  한자·가나와 나눔). `-c opensearch_nori_package=true`로 배포하면 패키지를 연결하고
  `ko`를 `nori`에 매핑합니다([Nori로 한국어 분석하기](../operations.md#korean-with-nori), 영문).

## 청크 크기

청크 크기는 기본값으로 토큰 수를 셉니다(`processing.chunking.length_unit: tokens`).
토큰 수는 로컬 추정치이며 모델을 호출하지 않습니다. 그래서 한국어·일본어·중국어 청크도
영어 청크와 같은 토큰 수, 최대 2,000토큰을 담아 Cohere Rerank 3.5의 문서당 한도
4,096토큰 안에 들어갑니다. 영어 텍스트는 네 배 큰 문자 크기에서와 똑같이 나뉩니다.
문자 수로 세면(`length_unit: chars`) 한글·한자·가나 한 글자가 토큰 하나쯤이므로
8,000자짜리 한국어 청크는 약 6,000토큰이 되고, 한도를 넘은 뒷부분은 재순위화(rerank)되지
않습니다. 이때는 모든 크기를 문자 단위로 지정하고 이 문자들에 맞게 절반으로 줄이세요.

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

단위를 바꾸면 코퍼스를 다시 청크로 나누고 문서를 다시 추출합니다(증분 실행은 범위의
모든 문서를 다시 추출합니다).

`text_chunking` 단계는 두 경우에 경고하고, 어느 경고도 실행을 멈추지 않습니다. 크기를 문자 수로
세는데 코퍼스의 글자당 추정 토큰 수가 영어의 두 배 이상일 때(한글, 한자, 가나, 태국 문자, 그리스 문자,
히브리 문자, 데바나가리, 아랍 문자, 그리고 글자 하나가 토큰 한 개에서 세 개인 그 밖의 인도계·동남아시아·캅카스·
에티오피아 문자: [토큰 추정](../concepts/defaults-and-evidence.md#token-estimate)(영문)), 그리고 추정 토큰 수가 임베딩 모델의 입력 한도를 넘는 텍스트 단위가
있을 때(그 수와 가장 긴 것)입니다. 임베딩 모델은 긴 텍스트의 앞부분만 임베딩합니다. 경고는 텍스트 단위의
크기를 정한 설정 이름을 알려 줍니다.

## 한국어·CJK 답변 평가

`answer_match` 평가기는 한국어 조사와 단위를 허용하고, CJK 문자 옆의 띄어쓰기를 무시하며,
태국어를 뺀 모든 지원 언어의 예/아니요 답을 읽습니다("Não, ele não fez"는 '아니요'이고 "não há
dúvida"는 답이 아닙니다). 기본 정규화에서 token F1은 한자·한글·가나
한 글자를 토큰 하나로 셉니다(문자 단위 F1). exact match는 조사가 붙은 답을 여전히 낮게
셉니다. 단어 사이를 띄어 쓰지 않는 태국어·라오어·미얀마어·크메르어도 같은 방식으로 맞추고
점수를 매기며, 히브리어·아랍어 단어 앞에 붙은 접두 소사("בירושלים", "وبيروت")는 한국어 조사처럼
허용합니다. 독일어·스페인어·프랑스어·이탈리아어·포르투갈어 답변(질문의 언어 기준)은 그 언어의
관사도 지우고 영어 대신 그 언어의 수사와 '없음'을 뜻하는 말과 구("aucun", "no hay", "il n'y a
pas de")를 읽습니다(스페인어 "no"는 0이 아닙니다). `number` 항목은 언어와 관계없이 답변 첫 줄이
정답 수를 말하는지만 봅니다. 정답이 0이 아니면 첫 줄 어디에든 그 수(숫자, 수사, 한국어 고유어 수사,
한자 수사)가 있으면 맞습니다. 정답이 0이면 '없음'을 말하고("No hay proveedores", "仕入先はありません",
"공급업체는 없습니다") 질문에 없는 수를 쓰지 않아야 맞습니다(로트 7을 물은 질문에 "En el lote 7 no hay
proveedores"는 0). 어느 수가 개수인지는 같은 실행의 LLM 심사(judge)가 판단합니다.
규칙은 [`answer_match`](../reference/evaluation-output.md#answer_match)(영문)에 있습니다.

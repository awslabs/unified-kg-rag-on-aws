# 평가 (`run-eval`)

> 🇬🇧 English version: [evaluate.md](./evaluate.md)

`run-eval --data-path <dataset.json>`은 데이터셋의 모든 질문에 답한 뒤 답변과 출처를
채점합니다. 평가기 셋은 LLM 없이 비용 없이 동작하고(기본값), 둘은 LLM 심사 모델을 씁니다.
전략을 여럿 주거나 `--repeats`를 주면 짝지은 비교가 됩니다.

모든 플래그와 기본값은 [CLI 레퍼런스](../reference/cli.md#run-eval)(영문)에 있습니다.
결과 파일의 필드별 내용과 평가기마다의 채점 방식은
[Evaluation output](../reference/evaluation-output.md)(영문), 공개 벤치마크를 코퍼스와
데이터셋으로 바꾸는 방법은 [Benchmarks](./benchmarks.md)(영문)에 있습니다.

## 평가기

`evaluation.enabled_evaluators`로 고르며(한 번의 실행에서는 `run-eval --evaluators
a,b`), LLM이 필요 없는 세 개가 기본으로 켜져 있고 데이터셋 필드가 없는 질의는 건너뜁니다.
심사 평가기는 선택 사항입니다. `ragas`는 지표 다섯 개를 위해 답변마다 심사 호출을 여러 번 하고
(`context_precision`은 검색된 컨텍스트마다 한 번, 최대 `evaluation.ragas_max_contexts`인 20번)
`eval` extra가 필요하며, `assertion`은 데이터셋에 단언문이 있어야 합니다. `ragas`를 더하려면
`run-eval --evaluators answer_match,retrieval,graph_aware,ragas`로 실행하거나
`enabled_evaluators`에 넣으세요. `langchain` 평가기는 삭제했습니다(`correctness`가
`ragas`의 `answer_correctness`와 같은 것을 쟀습니다). 아직 이를 나열하거나
`evaluation.langchain_metrics`를 설정한 설정 파일은 경고와 함께 그 항목 없이 로드됩니다.

| 평가기 | LLM | 데이터셋에 필요한 필드 | 주요 지표 |
|---|---|---|---|
| `answer_match` | 없음 | `answer`(+ `answer_aliases`) | `answer_contains`(대표 지표), `exact_match`, `token_f1` |
| `retrieval` | 없음 | `reference_sources` | `hit_at_k`, `recall_at_k`, `ndcg_at_k`, `mrr`(k = `evaluation.retrieval_k`, 기본값 5. 목록이면 이후 k마다 `hit_at_<k>` 등을 추가) |
| `graph_aware` | 없음 | `expected_entities` / `expected_relationships` | 답변과 검색된 출처에서의 엔티티·관계 커버리지(재현율) |
| `ragas` | 심사 | `answer` | `answer_correctness`, `answer_relevancy`, `context_precision`, `context_recall`, `faithfulness` |
| `assertion` | 심사 | `assertions` | `assertion_recall`, `assertion_contradiction_rate`, `negative_assertion_violation_rate`(선택 사항) |

`answer_contains`는 답변 프롬프트가 요구하는 한 문장 답인 첫 줄을 읽고, 문맥을 인용하는
그 뒤의 뒷받침 부분은 읽지 않습니다. 답변 형식과 관계없이 같은 규칙을 씁니다. 첫 줄을 찾는
방법(도입 줄, 제목, 인용 표시)은
[Evaluation output: answer_match](../reference/evaluation-output.md#answer_match)(영문)에 있습니다.

`assertion`도 선택 사항입니다(`enabled_evaluators`에 추가). 답변마다 항목의 단언문(assertion)을
확인하며, 답변당 심사 호출을 `evaluation.assertion_trials`번(기본값 3) 하고 extra는 필요 없습니다.
자세한 내용은 [단언문, 길이 통제, 클로즈드북 기준선](#단언문-길이-통제-클로즈드북-기준선)에 있습니다.
`ragas` 심사 평가기는 `eval` extra가 필요합니다(`uv sync --inexact --extra eval`, [설치](../getting-started/aws.ko.md#설치)). extra가
없으면 `run-eval`은 첫 질의 전에 extra 이름을 알려 주고 종료 코드 `2`로 종료하며,
`processing.ignore_errors: true`여도 같습니다. 심사 모델 없는 기본 실행에는 extra가
필요 없습니다. 그 밖에 켜 둔 평가기를 만들 수 없거나(예: 심사 모델의 Bedrock 접근 권한
없음) 설정을 거부하면 실행이 멈춥니다. `processing.ignore_errors: true`이면 그 평가기를 빼고
`run_manifest.dropped_evaluators`에 기록합니다. 채점은 모든 답변을 생성한 뒤에
시작하므로 평가기 오류가 나도 실행 결과는 버리지 않습니다. 해당 질의의 지표를 실패로
기록하고(쓸 만한 점수가 없는 심사 응답도 0이 아니라 실패), 종료 코드는
`--max-failure-rate`가 정합니다.

평가기마다의 채점 방식(`ragas` 컨텍스트 상한, `graph_aware`의 답변·검색 커버리지,
`retrieval`의 귀속과 파일 이름 매칭, `answer_match`의 구문 매칭, 채점하는 답 구간과
정규화)은 [Evaluation output: Evaluator details](../reference/evaluation-output.md#evaluator-details)(영문)에
있습니다. `retrieval`의 인용 지표(`citation_precision`, `citation_recall`)는 인용을 파일로
판정합니다. 참조 파일을 가리키는 인용은 인용한 단락이 그 인용이 붙은 주장을 뒷받침하는지와
상관없이 셉니다. 따라서 이 지표는 뒷받침(support)이 아니라 관련성(relevance)을 잽니다.

## 평가 데이터 형식

객체의 JSON 배열입니다. `question`만 필수이며, `expected_entities` /
`expected_relationships`는 `graph_aware`에만 필요합니다.

```json
[
  {
    "id": "q1",
    "question": "What are the main themes discussed in the documents?",
    "answer": "The main themes include AI, machine learning, and data processing.",
    "category": "general",
    "difficulty": "easy",
    "reference_sources": ["doc1.pdf", "doc2.txt"],
    "expected_entities": ["AI", "machine learning", "data processing"],
    "expected_relationships": [
      { "source": "AI", "target": "machine learning" },
      "machine learning -> data processing"
    ],
    "metadata": { "search_strategy": "global", "answer_aliases": ["AI and ML"] },
    "assertions": [
      "The documents discuss machine learning.",
      { "text": "The documents describe quantum hardware.", "kind": "negative" }
    ]
  },
  {
    "id": "q2",
    "question": "How do entities X and Y relate to each other?"
  }
]
```

- `assertions`(`assertion` 평가기용): 좋은 답변이 뒷받침해야 하는 문장(문자열 또는
  `{"text", "kind": "positive"}`)이나 말하면 안 되는 문장(`"kind": "negative"`, 예: 이미 알려진
  환각)이며, 검토자를 위한 `source`를 붙일 수 있습니다. 답변과 같은 언어로 쓰세요.
- `answer`와 `metadata.answer_aliases`는 문서의 언어가 아니라 답변의 언어, 곧 질문의 언어로
  씁니다(답변 프롬프트가 질문의 언어로 답합니다). `answer_match`는 정답을 답변 안의 구절로 읽으므로
  올바른 답 `The crisis was in 1997.`도 `1997년`에 대해서는 0점입니다. 말뭉치와 다른 언어로 묻는
  질문에는 정답을 질문의 언어로 주거나 언어별 형태를 별칭으로 나열합니다
  (`"answer_aliases": ["Yun Chi-ho", "윤치호"]`). `number` 항목(`metadata.answer_type`)은 어느
  언어에서나 수로 읽습니다. `run-eval`은 정답이 질문과 다른 언어로만 쓰인 항목을 WARNING 한 번으로
  알립니다(라틴 문자 정답은 제외합니다. 어느 문자로 쓴 답변이든 라틴 문자 이름은 그대로 인용합니다).
- 항목별 `metadata`(예: `search_strategy`)는 그 질문에 한해 CLI 기본값보다 우선합니다.
  `id`는 `query_id`로 써도 됩니다.
- `metadata.answer_type`은 `answer_match`가 구조가 있는 정답을 읽는 방식을 정합니다.
  `number`는 답변 첫 줄 어디에든 정답 수(숫자, 수 단어, 단위 앞의 고유어·한자 수사: `세 곳`,
  `三社`, `两万亿元`(万 뒤의 亿는 万을 곱해 2×10¹²). 万·億 앞에서 수를 끝내는 중국어 소수는 다른 한자 수사처럼 어느 언어의 답변에서든 읽음: `一点五万元`, `十点五万元`이고 12,000인 `一点一万二千元`은 아님. 갖은자는 올바른 금액에서만 수: `壹拾万元`, `金壱萬円`, `叁佰圆整`이고 `大陆人`, `大陆元首`는 아님. 兆는 금액을 끝낼 수 있는 자리(단위, 수사, 가나, 문장 부호 앞이나 끝)에서 10¹²이고(`3兆円`, `新台币3兆元`, `3兆美元`, `1兆2000億円`), 그 밖의 한자·라틴 문자 앞에서는 메가(mega) 접두어라 앞의 숫자가 수(`5兆瓦`는 5, `2.4兆赫`는 2.4). 다만 兆가 메가로 쓰이지 않는 일본어 답변에서는 그 자리에서도 곱함(`3兆回`는 3×10¹²). 앞에 수가 없는 兆는 낱말의 한 글자라 수를 시작하지 않음(`预兆三个`, `前兆三件`은 3). 한국어 조(10¹²)와 경(10¹⁶)은 공백, 단위, 조사 앞에서 억처럼 곱하고(`3조 원`, `1.5조원`, `3조에`) 다른 한글 앞에서는 낱말의 첫 글자라 앞의 숫자가 수이며(`3조각`, `3경기`는 3), 조문 `제3조`는 수가 아님. 숫자로 쓴 수는 숫자나 곱수에서 끝나므로 뒤 낱말의 첫 글자는 그 수의 자리가 아님(`3만 이상`은 30,000, `8万兩`은 80,000). 목록 번호, 인용 표시, 서수는 수가 아님)가 있으면 맞고, 정답이 0이면 '없음'을 말하면서
  질문에 없는 수를 쓰지 않아야 맞습니다(어느 수가 개수인지는 LLM 심사가 판단). `set`은 `metadata.answer_items`(문자열 목록)의
  항목이 순서나 형식과 관계없이 모두 답변에 있어야 맞습니다.
  `metadata.answer_candidates`(답변이 고를 수 있는 이름)가 있으면 답하는 부분(추출한 스팬,
  없으면 첫 줄과 바로 뒤의 목록)에서 그 밖의 후보를 말하지 않아야 맞습니다. 뒤에 나오는
  `Delta is fourth` 같은 문장은 고른 후보가 아닙니다. `metadata.decline_is_correct: true`는
  데이터에 없는 대상을 묻는 질문에서 답변 거절을 정답으로 채점합니다. `prepare-benchmark
  structural`이 이 필드를 씁니다([Evaluation output: answer_match](../reference/evaluation-output.md#answer_match), 영문).
  한자 수사의 알려진 한계: 줄 끝의 兆는 10¹²이고(`带宽为100兆`, 100Mbps가 10¹⁴), 일본어가 아닌 답변에서 단위가 아닌 낱말 앞의 兆는 접두어입니다(`3兆的预算`은 3). 亿亿는 읽지 않고(`一亿二千万亿元`은 220,000,000), 조사 앞의 조는 모둠을 셀 때도 10¹²이고(`2조로 나눴다`는 2×10¹²), 공백 하나가 두 금액을 잇고(`5万 3亿元`은 5.0003×10¹², `2만 억원`은 2×10¹²), 소수점이 있는 갖은자 수사 묶음은 금액이 아니라 그 뒤에 남은 万만 10,000으로 읽습니다(`壹点伍万元`).
  태국어·라오어·크메르어 글자에 붙은 숫자, 아랍 문자나 인도계 문자의 낱말이 바로 뒤에 붙은 숫자, 히브리어·아랍어·암하라어
  접두 소사 뒤의 숫자도 수이고(`มีพนักงาน42คน`, `1964లో`, `ב-1990`), 중국어·일본어·태국어 낱말에 붙은 빼기 기호는 이름 안에서도 수의 부호입니다(`增长率为-3.2%`,
  `気温は-5°C`). 그래서 정답 19는 `新冠-19`와 맞지 않습니다. 한국어는 부호 앞을 띄어 쓰므로 한글에 붙은 대시는
  하이픈이고(`코로나-19`는 19), 공백 뒤나 맨 앞의 부호는 그대로 읽습니다(`-3억 원`). 같은 단위를 쓴 두 수 사이의
  대시는 범위이고(`2020年-2021年`, `3억-5억 원`), 뒤의 수가 같은 종류의 더 큰 단위를 쓸 때도 범위입니다
  (`2020年1月1日-2022年12月31日`, `6个月-1年`). 수의 `%`, `°`, 통화 기호 뒤에 붙은 대시도 범위이고(`5%-10%`),
  물결표는 언제나 범위입니다(`3~5명`은 3과 5). 문장 부호는 뒤에 공백이 없어도 두 낱말이나 수를
  나누지만(`iOS、Android`, `42，2024年`), 낱말 안에 쓰는 부호는 나누지 않습니다. `US/Canada`는 한
  낱말이므로 정답이나 별칭에 그대로 적습니다.
- 코퍼스로 답할 수 없는 질문에는 `"metadata": {"answerable": false}`를 지정하세요. 어떤
  평가기로도 채점하지 않고 `abstention_statistics`
  ([Run summary](../reference/evaluation-output.md#run-summary), 영문,
  [답할 수 없는 질문과 거절](#답할-수-없는-질문과-거절))에만 셉니다.
- 파일은 질의를 실행하기 전에 검증합니다. 읽을 수 없는 파일, 비어 있거나 배열이 아닌
  데이터셋, `question` 누락, 중복 ID, 타입이 틀린 필드(목록이 아닌 `expected_entities`,
  문자열이나 문자열 목록이 아닌 `answer_aliases`), RAG 체인이 거부하는 `metadata`(알 수
  없는 `search_strategy`, 또는 체인이 거부하는 `filters`: 빈 목록 같은 잘못된 값이나
  항목의 전략이 거부하는 키. 비교 실행이면 비교하는 모든 전략으로 확인)가 있으면
  `Error: invalid evaluation dataset:`과 항목 번호, ID를 출력하고 종료 코드 2로 멈춥니다.

## 답할 수 없는 질문과 거절

모든 질문에 답하는 RAG 시스템은 코퍼스로 답할 수 없는 질문에도 답합니다. 거절하는 능력을
측정하려면 `"answerable": false`로 표시한 질문을 데이터셋에 섞고(`prepare-benchmark
musique --unanswerable N`이 코퍼스로 답할 수 없도록 걸러 낸 질문 집합을 만듭니다:
[Benchmarks](./benchmarks.md#unanswerable-questions), 영문) `search.abstention.mode: mark`로
실행해 모델의 거절을 인식하게 하세요([질의: 답변 거절](./query.ko.md#답변-거절)). 그러면
다음과 같이 채점합니다.

- 답할 수 있는 질문에서 거절하면 오답입니다. `answer_match`는 0점을 주고(답변 구간 추출
  호출 없음) 보고서에 `abstained`를 남깁니다.
- 답할 수 없는 질문은 거절했는지로만 채점합니다.
- `abstention_statistics`에 거절 `precision`(거절 중 답할 수 없는 질문의 비율), `recall`(답할
  수 없는 질문 중 거절한 비율), `f1`, `answerable`·`unanswerable` 비율, 그리고 `answer_match`
  지표마다 `coverage`(답한 비율), `accuracy`(답할 수 있는 질문 전체, 거절은 0),
  `selective_accuracy`(답한 질문만), `overall_accuracy`(맞힌 답이나 맞는 거절, 두 종류
  전체)를 보고합니다. coverage와 accuracy를 함께 읽으세요. 거절을 늘리면 selective
  accuracy는 오르고 coverage는 떨어집니다. 개수는 `completed`(답변 생성이 실패하지 않은
  결과) = `abstained`(거절) + `answered`(거절하지 않음)와 `failed`입니다. 답변 생성이 실패한
  결과는 거절이 아니므로 recall을 낮추고, 답할 수 있는 질문이면 accuracy에서 0점입니다.
  실패가 거절로 보이지 않습니다.
- 비교(`--search-strategy a,b`, `--baseline-results`)는 거절도 짝지어 비교합니다.
  `abstention/recall`(답할 수 없는 질의마다 거절 여부)과 `abstention/precision`(거절 중 답할
  수 없는 질문의 비율. 구간은 질의를 재표본추출해 구합니다)이 `deltas_vs_baseline`에 지표와
  함께 들어가므로 `--fail-if abstention/recall:ci_high<0`으로 뒷받침되는 하락을 게이트로
  걸 수 있습니다.
- 저장된 결과마다 `abstained`, `abstention_reason`, `context_sufficient`,
  `insufficiency_reason`과 전략의 실행 기록(`strategy_records`: `iterative`의 라운드 수, 멈춘 이유,
  판정과 `structured`의 계획, 상태)이 남으므로 결과
  파일만으로 실행을 분석할 수 있습니다
  ([Evaluation output: Result files](../reference/evaluation-output.md#result-files)(영문)).
- `mode: off`이면 빈 컨텍스트에 대한 고정 문구만 거절로 세므로 recall은 하한값입니다.
  `mark`는 답변 프롬프트를 바꾸므로 `mark` 실행과 `off` 실행은 두 비교군으로
  비교하세요(`off`로 실행한 뒤, 그 결과 파일을 `--baseline-results`로 지정해 `mark`로
  실행).

## 예시

```bash
run-eval --data-path my_eval_data.json --config-path config.yaml

run-eval --data-path my_eval_data.json \
  --search-strategy global --search-type vector --config-path config.yaml

run-eval --data-path s3://my-bucket/eval/my_eval_data.json \
  --output-directory s3://my-bucket/eval/results/ --config-path config.yaml
```

두 경로 모두 `s3://` URI를 받으므로 `run-eval`도 CDK 스택에서 일회성 태스크로
실행할 수 있습니다([After deploy](../../iac/README.md#5-evaluate-from-inside-the-vpc), 영문).
결과는 실행이 끝날 때 `aws.s3.encryption` 설정으로 올리며, 업로드가 실패하면 0이 아닌
코드로 끝나고 로컬 파일을 남깁니다(경로를 출력). S3에는 설정의 `aws.profile_name` /
`aws.region_name`으로 접속하며, 셸의 `AWS_PROFILE` / `AWS_REGION`은 설정이 비워 둔 경우에만
그 값을 채웁니다. 실행 주체에는 데이터셋에 대한
`s3:GetObject`와 접두사에 대한 `s3:PutObject` 권한이 필요합니다.

`run-eval`은 출력 디렉터리 아래 자기만의 하위 디렉터리 `run_<timestamp>_<id>`에 쓰며
(`evaluation.run_subdirectories`), 그 안에 실행마다
`evaluation_{results,reports,summary}_<strategy>_<timestamp>.json`을 씁니다(질의가 여러 전략을
썼으면 `<strategy>`가 빠짐). 전략이 다른 파일은 이름순이
시간순과 다르므로 최신 실행은 수정 시각(`ls -t`)으로 찾으세요. 요약에는 지표별 통계,
채점/실패/건너뜀 개수, 답변 거절, 재순위화와 가드레일 집계, 그리고 무엇을 측정했는지 기록해 두 실행을 비교할 수 있게 하는 실행
매니페스트가 있습니다([Evaluation output](../reference/evaluation-output.md), 영문).
콘솔에도 같은 요약이 출력되며, 실패 허용 기준(`--max-failure-rate`)은 모든 실행에
적용됩니다. 이 기준은 실패한 답변뿐 아니라 품질이 떨어진 채 나간 답변도 셉니다. 재순위화
호출이 실패한 질의(재순위화 모델이 스로틀링되면 융합 순서를 그대로 씀, 재순위화를 시도한 질의
기준)와 검색 단계의 실패를 전략이 흡수한 답변(`degraded_queries`, 단계별로는 `degraded_step_counts`.
`processing.ignore_errors`에서 실패한 질의 번역이나 엔터티·키워드 추출, auto 라우터와 후속 질문 재작성도
포함)입니다. 그래서 기본값
1.0에서는 모든 재순위화 호출이 실패한 실행이 종료 코드 1로 끝나고, `--max-failure-rate 0.05`는
5%를 넘게 실패한 실행을 실패로 처리합니다. 비교 결과는 실행마다 재순위화 실패와 품질이 떨어진
답변의 개수와 비율을 알리고, 비교한 실행 사이에 그 비율이 우연 이상으로 다르면(가장 낮은 비율과
가장 높은 비율의 양측 Fisher 정확 검정(Fisher's exact test) p가 0.05 미만) 차이에 실패의 영향도
섞이므로 더 강하게(`NOT COMPARABLE AS IS`) 경고합니다. 우연 범위 안의 차이(예: 1/40과 0/40)에는
p값과 함께 안내만 남깁니다. 재순위화가 꺼져 있거나 만들 수 없는 경우
(`disabled`, `unavailable`)는 실패한 호출이 아닙니다.

## 전략 비교

`run-eval --search-strategy local,mix,global --repeats 3`은 같은 질의를 전략마다
`--repeats`번 답하고 채점하며(지정한 전략이 항목별 `search_strategy`보다 우선. 전략은 플래그 하나에
나열하며, `--search-strategy`를 두 번 주면 사용법 오류), 실행마다
결과 파일을 저장하고 `evaluation_comparison_<timestamp>.json`과 함께 `.csv`(전략, 측정값,
질의마다 한 행)와 `.md`(표, 게이트, 경고. 풀 리퀘스트나 CI 작업 요약용)를 추가로 씁니다.

읽는 방법은 다음과 같습니다.

- **짝지은 차이.** `deltas_vs_baseline.<s>.<metric>`은 각 전략을 처음 나열한 전략과 두
  전략이 모두 채점한 질의에서 짝지어 비교합니다. `mean_delta`, 95% 짝지은 부트스트랩
  구간(`ci_low`/`ci_high`), `wins`/`ties`/`losses`가 있으며, 질의마다 반복 평균을 먼저
  구합니다. 하위 질문을 공유해 서로 이어진 질문(`prepare-benchmark musique`가 쓰는
  `metadata.question_group`)은 독립이 아니므로 질문 대신 묶음 단위로 다시 뽑습니다
  ([Benchmarks: Tune and test halves](./benchmarks.md#tune-and-test-halves)(영문)).
  실패한 답변은 상대가 채점한 지표에서 0점이므로 실패로 이득을 볼 수 없습니다.
  표에는 차이마다 `pairs`와 `unpaired` 질의 수가 나옵니다. 판정 모델이 채점하지 못한 질의는
  짝을 이루지 못하며, 전략마다 그 수가 다르면 경고합니다.
- **차이를 믿을 수 있는 경우.** 지표 하나를 미리 주 지표(primary metric)로 정하세요
  (`--primary-metric`, `evaluation.primary_metric`. 답변을 채점하면 기본값은
  `answer_match/answer_contains`). 주 지표의 차이는 비교한 전략 수만큼만 보정합니다. 나머지
  지표는 보조 지표로 모두 묶어 Holm 방법으로 보정하고(비용 측정값은 비용끼리), `adjusted_p_value`가
  0.05보다 작으면 여러 차이를 함께 읽어도 남는 차이입니다. 표에는 `Holm p`로 나옵니다(묶음마다
  크기에 맞춰 몬테카를로 재표본을 최소 20 x 검정 수 / 0.05개 뽑으므로 전략과 비교군이 많아도
  기각할 수 있습니다. 기본 재표본 수는 `evaluation.resamples`, 2,000). 차이의
  크기는 `ci_low`/`ci_high`(보정 전)나 `adjusted_ci_low`/`adjusted_ci_high`(묶음 전체에 대한
  동시 구간)로 읽으세요. 지표 열 개를 보정 없이 읽으면 같은 설정끼리 비교해도 30-40%의 비교에서
  우연히 차이가 나타납니다. 비교는 무엇을 찾을 수 있었는지도 알려 줍니다. 차이마다 `mde`(묶음
  기준은 `adjusted_mde`)가 이 실행이 검정력 80%로 찾는 가장 작은 차이이고, 반복이 있으면
  `variance`가 분산을 질문 사이와 반복 사이로 나눕니다. 표 아래 한 줄이 주 지표에 대해 이를
  알려 줍니다(MuSiQue 질문 70개, 반복 2회에서 "this run detects differences of about 0.106 or
  more ...; twice the repeats would detect about 0.100 and twice the questions about 0.075").
  모든 쌍의 점수가 같으면 이를 추정할 편차가 없으므로 `mde`는 null이고, 그 줄이 그렇게 알려 줍니다.
  `mde`보다 작은 차이가 유의하지 않다는 것은 차이가 없다는 뜻이 아니며, 반복보다 질문을
  늘리는 쪽이 더 좁혀 줍니다. 같은 설정을 두 번 실행해 잡음 수준을 확인하세요.

  "이 데이터에서 전략 X가 더 나은가"를 결정하는 지표는 다음과 같습니다(나머지는 기술 지표이며
  보조 지표로 계속 Holm 보정합니다).

  | 데이터셋에 있는 것 | 결정에 쓰는 지표 |
  |---|---|
  | 정답 | `answer_match/answer_contains`(주 지표: 스팬 모델의 잡음이 없음), `retrieval/recall_at_k`, `retrieval/citation_recall`, 비용(`usage/cost_usd`, 지연 시간) |
  | 단언만 | `assertion/assertion_recall`과 쌍 비교 판정 |
  | 답할 수 없는 항목 | `abstention/recall` |

  추출한 스팬의 exact match와 token F1은 논문과 비교하는 용도이며 결정에는 쓰지 않습니다(스팬
  모델의 잡음이 들어 있음). `graph_aware`는 기대 엔터티가 있을 때만 적용됩니다. 진단 지표
  `answer_length`와 `attributable_fraction`은 답변을 설명할 뿐이며 어느 묶음에서도 검정하지
  않습니다.

  `deltas_by_category`는 차이를 데이터셋 `category`별로 나누며, 범주와
  지표 수에 따른 다중 비교 보정을 하지 않으므로 여러 개 가운데 하나만 0을 벗어난 결과는
  탐색적으로 읽으세요. `--closed-book`을 쓰면 `deltas_by_closed_book`이 같은 방식으로 차이를
  답변 모델이 검색 없이 비교군 반복의 절반 이상에서 맞힌 질문(`known`, 주 지표 기준. token F1
  같은 연속 지표는 평균 0.5 이상, 실패한 답변은 0으로 계산)과 나머지 질문(`unknown`)으로
  나눕니다. `unknown` 쪽이 검색이 더하는 부분을 보여 주며, 전체 차이에서는
  이 부분이 가려질 수 있습니다. 이것도 보정하지 않는 탐색적 결과입니다.
- **맞비교 판정.** `--pairwise-judge`는 GraphRAG / LightRAG 논문의 맞비교 LLM 판정(포괄성,
  다양성, 이해 도움, 직접성)을 더하며, 쌍마다 순서를 바꿔 두 번 판정합니다.
  `candidate_win_rate`는 `position_consistency`, 그리고 답변 길이 구간별 승률(`length`)과 함께
  읽으세요. LLM 판정 모델은 긴 답변을 선호하므로, 길이 비율이 커질수록 승률이 오르면 품질이
  아니라 길이의 효과입니다. 기준마다 승률 0.5에 대한 부호 뒤집기 `p_value`가 있고, 비교한
  모든 전략의 기준이 Holm 묶음 하나(`pairwise`)를 이루므로 승리가 유효한지는
  `adjusted_p_value`(보고서의 `Holm p`)로 판단하세요.
  `--pairwise-mode differential`은 두 답변이 다른 부분만 판정합니다(아래).
  첫 번째 반복의 답변을 판정하며, `--pairwise-repeats all`은 모든 반복을 판정합니다(호출 수는
  `--repeats`배). 이때 질의마다 반복의 점수를 먼저 평균한 뒤 질의끼리 평균합니다.
- **비용과 지연 시간.** `cost.strategies.<s>`와 `cost.deltas_vs_baseline`은 답변의 질의당
  호출, 토큰, 지연 시간을 지표처럼 짝지어 보여 줍니다. 실패한 답변은 실패하기 전까지 쓴
  만큼 셉니다. 전략마다 `embedding_calls_per_query`와 `embedding_input_tokens_per_query`도
  보여 주며, `observability.enabled`이면 `stage_latency_seconds`에 스팬 이름(`kg_rag.retrieve`,
  `chat <model>` 등)마다 그 스팬을 연 답변 수와 답변당 걸린 시간의 평균, p50, p95를 담습니다(실행
  요약에도 같은 항목이 있습니다). 겹치는 스팬은 각각 세므로 단계 합계가 지연 시간보다 클 수
  있습니다.
- **실행 순서.** 기본값은 번갈아 답하기입니다(`--run-order interleaved`,
  `evaluation.run_order`). 질의 하나를 모든 전략과 반복이 답한 뒤 다음 질의로 넘어가며,
  질의마다 실행 순서를 뒤집습니다. 그래서 실행 도중 느려지는 서비스나 앞선 실행이 데운
  캐시가 지연 시간 차이로 나타나지 않습니다([측정 결과](../concepts/defaults-and-evidence.md#how-the-measurements-were-run)(영문)). `--run-order sequential`은 실행을 하나씩 차례로 답하고,
  도중에 멈추면 끝난 실행을 남기며, 지연 시간 차이가 시간의 영향도 잰다고 경고합니다.
  따로 실행한 결과를 비교할 때(`--from-results`, `--baseline-results`)도 같은 경고가 나옵니다.
- **반복.** 반복마다 질의의 엔티티와 키워드를 다시 추출하므로
  (`--repeat-extractions resample`, `evaluation.repeat_extractions`) `repeat_stdev`에 추출의
  변동도 들어갑니다. 질의와 반복마다 빠른 모델 추출 호출이 한 번씩 듭니다. 한 반복 안의
  전략과 비교군은 추출을 공유하므로 같은 키워드로 검색을 비교합니다. 같은 질문을 동시에
  추출하면 진행 중인 호출을 함께 씁니다(먼저 시작한 쪽이 호출 비용을 내고 나머지는 캐시
  적중으로 셉니다. ABBA 순서라 비용을 내는 쪽이 번갈아 바뀝니다). `reuse`는 모든 반복에서
  한 번만 추출합니다.

모든 필드, 실패와 0점 채우기 규칙, 경고, 비용에 세는 항목은
[Evaluation output: Comparison](../reference/evaluation-output.md#comparison)(영문)에 있습니다.

패키지에는 모델 가격이 들어 있지 않습니다. USD 추정치가 필요하면 사용하는 리전의 현재
[Amazon Bedrock 가격](https://aws.amazon.com/bedrock/pricing/)을 100만 토큰 단위로,
사용량 기록이 쓰는 모델 ID(`usage.by_model`. 팩터리가 추론 프로필을 확정했으면
`global.<model>` 같은 프로필 ID)를 키로 채우세요. 기본 ID나 한 프로필의 항목은 그 모델의 모든 프로필에 적용됩니다. 실행에 쓰는 프로필마다 가격을 넣으세요. Amazon Bedrock은 지역 프로필(`us.`, `eu.`, `jp.`)을 `global.`보다 약 10% 비싸게 청구하므로 `global.` 가격만 있으면 지역 프로필 실행을 낮게 계산합니다. 같은 `models.prices`로 콘솔의 답변과 대시보드 비용, 수집 실행의 비용 추정과 예산([수집: 실행 예산](./ingest.ko.md#실행-예산과-비용-추정))도 계산합니다. 가격이 없는 모델을 쓴 답변은 추정치가
없고 비교가 경고합니다. `input_tokens`에는 프롬프트 캐시 읽기·쓰기 토큰이 들어 있습니다.
그 단가(`cache_read_per_million_tokens`, `cache_write_per_million_tokens`)를 주면 따로
계산하고, 없으면 입력 단가로 계산합니다. 캐시 읽기는 Claude에서 입력의 20분의 1 ~ 10분의 1이므로
상한값이고, 캐시 쓰기는 Claude와 GPT-5.6 이후 모델에서 입력의 1.25배이므로 하한값입니다(GPT-5.6
이후 모델은 1,024토큰 이상인 프롬프트를 모두 캐시에 씀).
1시간 캐시 쓰기(`aws.bedrock.query_prompt_cache_ttl: 1h`. 사용량 `cache_write_1h_input_tokens`,
쓰기 토큰의 일부)는 따로 청구되므로 `cache_write_1h_per_million_tokens`로 계산합니다(Claude에서
입력 단가의 2배, 5분 쓰기는 1.25배). 없으면 쓰기 단가로 계산하므로 하한값입니다.
재순위화(rerank) 모델도 검색 단위(search unit) 1,000개당 가격으로 넣습니다(사용량
`rerank_search_units`: 문서 100개까지의 재순위화 요청 하나에 1단위. Amazon Bedrock은 질의를
포함해 500토큰이 넘는 문서를 여러 개로 계산하므로 기본 1,200토큰 청크(영어 약 4,800자)는
3개쯤입니다. 토큰은
문자 체계를 고려한 추정치라 청구서와 1단위쯤 다를 수 있습니다. 로컬 크로스 인코더는 0).

```yaml
models:
  prices:
    "global.<answer-model-id>":
      input_per_million_tokens: 0.0
      output_per_million_tokens: 0.0
      cache_read_per_million_tokens: 0.0
      cache_write_per_million_tokens: 0.0
    "global.<fast-model-id>": {input_per_million_tokens: 0.0, output_per_million_tokens: 0.0}
    "<rerank-model-id>": {per_thousand_rerank_search_units: 0.0}
    "<embedding-model-id>": {embedding_per_million_tokens: 0.0}
```

임베딩 요청은 모델 호출과 따로 셉니다(`embedding_calls`, 그리고 `embedding_input_tokens`:
Titan이 보고한 값, 없으면 문자 체계를 고려한 추정치, `embedding_estimated_calls`). 임베딩 모델
항목에 `embedding_per_million_tokens`가 있으면 가격에 넣고, 없으면 USD에서 빼며 비교가 그
모델을 알려 줍니다. 그래서 전에 쓴 가격 목록도 나머지는 그대로 계산합니다.

추정치는 사용량에 기록된 호출만 다룹니다. botocore가 다시 보낸 요청(`request_retries`), 실패한
호출(`failed_calls`), 예열 질의는 가격에 들어가지 않으므로 CloudWatch 호출 수와 청구액이 조금
더 많을 수 있습니다(측정 결과:
[Usage records against the bill](../concepts/defaults-and-evidence.md#usage-records-against-the-bill), 영문).

## 구성 비교군

`--arm NAME=overlay.yaml`은 전략뿐 아니라 구성을 비교합니다. 비교군(arm)은 실행 구성에
오버레이(구성 위에 병합하는 YAML 매핑)를 덮은 구성으로 같은 데이터셋에 답하며, 자체 체인으로
모든 `--search-strategy`를 실행하고 기본 실행과 번갈아 답합니다. 비교군을 늘리려면 플래그를
여러 번 지정하세요. `,namespace=NAME`을 붙이면 그 비교군은 다른 인덱스 네임스페이스(예: 다른
설정으로 수집한 것)를 질의합니다. 같은 코퍼스와 설정이라도 다른 네임스페이스에 빌드하면
복사본이 아니라 다른 빌드이므로(요약 트리와 일부 설명이 다름:
[범위와 네임스페이스](../concepts/scopes-and-namespaces.ko.md#소스-범위)), A/A 잡음 수준은 같은
네임스페이스의 비교군으로 잽니다.

```bash
# 재순위화 끄기와 켜기, 그리고 잡음 수준을 재는 A/A 복사본.
printf 'providers:\n  rerank:\n    kind: none\n' > norerank.yaml
: > aa.yaml
run-eval --data-path eval.json --search-strategy local,mix --repeats 2 \
  --arm norerank=norerank.yaml --arm aa=aa.yaml --config-path config.yaml
```

- 비교군의 실행은 파일과 비교 결과에서 `<strategy>@NAME`(`local@norerank`)으로 표시되며, 같은
  전략의 기본 실행과 짝지어 비교하므로 그 차이는 오버레이의 효과입니다. 기본 전략들은 평소처럼
  첫 번째 전략과 비교합니다. 비교군의 차이는 첫 번째 전략과 비교한 전략의 차이와 묻는 질문이
  다르므로 따로 Holm 묶음(`arm_primary`, `arm_secondary`, `arm_cost`, `arm_pairwise`)으로
  보정합니다.
- 오버레이는 구성 파일처럼 검증합니다(`--allow-unknown-keys`가 없으면 알 수 없는 키에서
  종료 코드 2로 멈춤). 오버레이가 지정한 상대 경로(SQLite 저장소, 시드 그래프, 스키마 파일)만
  오버레이 파일의 디렉터리를 기준으로 풀고, 지정하지 않은 경로는 실행 구성의 것을 그대로 쓰므로
  비교군은 실행과 같은 저장소를 읽습니다. 모든 비교군은 기본 실행과 같은 방식으로 채점하므로 오버레이의
  `evaluation` 섹션과 `models.roles.evaluation` / `answer_span`은 경고와 함께 무시합니다.
  LLM 판정 모델을 지정하지 않았으면 기본 실행과 모든 비교군의 답변 모델을 함께 보고(가능하면
  그중 어느 것도 아닌 모델로) 고른 뒤 비교군을 만들기 전에 고정하며, 답변 구간 추출 모델은
  실행의 것을 씁니다.
- 비교한 실행들의 LLM 판정 모델, 판정 추론 강도, ragas 임베딩 모델이 다르면(`models.embedding`을
  바꾼 비교군, 다른 호출의 `--baseline-results`나 `--from-results` 실행) 판정 지표의 차이에
  판정 모델의 차이도 섞인다고 경고합니다.
- 실행 매니페스트는 비교군 실행마다 `arm`(이름, 오버레이 경로와 sha256, 네임스페이스. 이번 릴리스 전에 저장한 실행은 `suffix`라는 이름으로 기록)과
  `compared_runs`를 기록하므로 `--from-results`가 같은 짝을 다시 만듭니다. 실행마다 그
  전략의 답변이 인용하는지(`search.citations`를 전략별로 판정한 값, 매니페스트의
  `citations.strategies`)가 다르면 답변 프롬프트도 다르다고 경고합니다. `global`과 `drift`는
  기본값으로 인용하지 않으므로, 맵에서 같게 맞추지 않으면 다른 전략과 비교할 때 경고합니다.
- 같은 방식으로, 실행마다 답변 프롬프트(`search.answer_prompt_style`을 전략별로 판정한 값,
  매니페스트의 `answer_prompt_style`)가 다르면 차이에 전략뿐 아니라 프롬프트의 차이도 섞인다고
  경고합니다. comprehensive 답변은 여러 문단의 마크다운 답변이고 concise 답변은 직접 답하는 한
  문장입니다. `global`은 기본값이 comprehensive이므로, 맵에서 같게 맞추지 않으면 다른 전략과
  비교할 때 경고합니다. 이 값을 기록하기 전에 저장한 실행은 알 수 없음으로 보고 경고 하나에
  모아 알립니다. 점수는 바뀌지 않습니다. 두 경고 모두 라우팅 대상마다 값이 다를 수 있는
  `auto` 실행은 맵 전체로 비교합니다. 두 `auto` 실행은 맵이 같아야 경고하지 않으며, 경고는
  각 맵을 `per strategy (global comprehensive, else concise)`처럼 보여 줍니다.
- 오버레이가 질의 추출(질문마다 한 번씩 호출하는 번역, 엔터티, 키워드)을 바꾸지 않으면 비교군은 기본
  실행의 추출 결과로 검색합니다. 추출 모델, 기본 계층의 추론 강도(effort),
  `search.output_ceilings.query_extraction`, `models.default_max_output_tokens`, LLM
  제공자(kind, `base_url`, temperature, 출력 상한, 컨텍스트 창), Bedrock 리전을 바꾸거나 `search.query_extraction_cache_size: 0`을 지정한 비교군은 직접
  추출합니다.
- 병합한 구성이 실행의 구성과 같고(캐시 크기 `search.query_extraction_cache_size`와
  `search.token_manager.token_count_cache_size`는 제외) 실행 자체의 인덱스를 쓰는 비교군은
  A/A 비교군입니다. 빈 오버레이(위의 `aa.yaml`), 무시되는 `evaluation` 섹션만 있는 오버레이,
  실행과 같은 값만 지정한 오버레이가 여기에 해당합니다. 그 차이가 이 데이터셋과 반복 횟수에서
  지표마다의 잡음 수준입니다. `,aa=true`(또는 `aa=false`)로 직접 지정할 수도 있습니다.
  매니페스트에 `arm.aa`로 기록되고 비교 결과의 `arm_roles`(`aa`)에 나열되며, 보고서와 터미널,
  콘솔은 이를 "(noise floor)"로 표시합니다. 폐쇄형 비교군처럼 모든 Holm 묶음과 `--fail-if` 게이트에서
  빠지므로 다른 검정의 보정을 넓히거나 실행을 실패시키지 않습니다. 기본 실행과 추출 결과를 공유하므로 이 잡음 수준에는 추출의 잡음이 빠집니다.
  `search: {query_extraction_cache_size: 0}` 오버레이로 만든 A/A 비교군은 직접 추출해 그 잡음을
  포함하며, 질문과 반복마다 추출 호출이 한 번 더 듭니다.
- 하이브리드와 한쪽 검색 비교: 오버레이에 `search: {search_type: lexical}`(또는 `vector`)을
  지정한 비교군은 기본 실행이 두 검색을 융합하는 자리에서 그 검색만으로 답하므로, 한 번의
  짝지은 번갈아 답하기 실행으로 비교합니다. `run-eval`에 `--search-type`을 주면 모든 실행과
  비교군에 그 값이 적용됩니다.
- 비교군 하나는 전략 하나만큼(답변과 워밍업) 들며, 나열한 전략 수만큼 곱해집니다.

## 한쪽 절반으로 고르고 다른 절반으로 보고하기

어떤 데이터셋으로 고른 설정을 같은 데이터셋으로 보고하면 실제보다 좋아 보입니다. 여러 실행
중 가장 좋은 것을 고르면 그 실행에 유리했던 잡음까지 함께 고르기 때문입니다.
`prepare-benchmark`는 모든 행에 절반을 표시하고(`metadata.split`: `tune` 또는 `test`, 질문
ID의 SHA-256 홀짝), `--split`은 한쪽 절반에만 답하므로 `tune`으로 고르고 `test`로 보고합니다.

```bash
run-eval --data-path bench/musique/eval_data.json --split tune \
  --search-strategy local --arm norerank=norerank.yaml --config-path config.yaml
run-eval --data-path bench/musique/eval_data.json --split test \
  --search-strategy local --arm norerank=norerank.yaml --config-path config.yaml
```

매니페스트는 절반(`dataset.split`)과 데이터셋을 뽑은 방법(`prepared.json`에서 읽은
`dataset.prepared`)을 기록하며, 다른 절반의 실행을 비교하면 다른 데이터셋이라고 경고합니다.
직접 만든 데이터셋은 모든 행에 `metadata.split`이 있어야 합니다. 절차와 한계는
[Benchmarks: Tune and test halves](./benchmarks.md#tune-and-test-halves)(영문)에 있습니다.

## 단언문, 길이 통제, 클로즈드북 기준선

열린(전역) 질문에는 정답이 없고, 맞비교 판정 모델은 긴 답변을 선호합니다. 이를 보완하는
선택 기능 세 가지가 있으며, 측정 실험으로 결정하기 전까지 어느 것도 기본값을 바꾸지
않습니다([Design: §9.3](../design/evaluation.md#93-length-controlled-judging-assertions-and-the-closed-book-arm), 영문).

1. Microsoft BenchmarkQED 방식으로 사용자의 코퍼스에서 질문과 단언문을 만듭니다(코드는 MIT
   라이선스이며 BenchmarkQED의 데이터는 쓰지 않음).

   ```bash
   prepare-benchmark assertions --source-directory corpus/ \
     --output-directory bench/assertions --questions-per-class 10 \
     --config-path config.yaml
   ```

   다섯 유형(`category`: `data_local`, `data_global`, `data_linked`, `activity_local`,
   `activity_global`)의 질문과 데이터 유형 셋의 단언문을 담은 `eval_data.json`,
   `text_units.jsonl`(단언문마다 인용한 텍스트와 파일, 오프셋. 세트를 믿기 전에 이것으로
   단언문을 검토하세요), `generation_report.json`(시드, 모델, 버린 항목, 사용량)을 씁니다.
   평가 모델(`models.roles.evaluation`)을 데이터 질문마다 3~4번, 그리고 클러스터와 활동
   질문마다 한 번 부르고, 텍스트 단위를 최대 `--max-units`개 임베딩하며, 쓴 호출과 토큰을
   출력합니다(`models.prices`가 있으면 USD 추정치도). 질문과 단언문은 `--language`
   (기본값 `processing.translation.source_language`)로 씁니다. 같은 시드와 같은 모델 응답이면
   같은 파일이 나옵니다. 실패한 호출은 그 항목만 버리고 보고서에 셉니다. 질문을 하나도 만들지
   못하면 아무것도 쓰지 않고 버린 항목을 밝히며 1로 종료하고, 모델 서버에 연결할 수 없으면 바로
   멈춥니다. 마지막에 쓴 내용을 채점하는 `run-eval` 명령을 출력합니다(`Score: run-eval ... --evaluators ...,assertion`,
   활동 질문에 채점할 다른 것이 없으면 두 전략에 대한 `--pairwise-judge`도). 평가기가 채점하지
   않는 항목이 있으면 `run-eval`이 WARNING 하나로 알립니다(`Unscored answers: 12 of 20 items carry assertions and the assertion evaluator is off ...`).
2. 답변을 단언문으로 채점하고 길이 편향 없이 맞비교합니다.

   ```bash
   run-eval --data-path bench/assertions/eval_data.json \
     --search-strategy global,mix --pairwise-judge --pairwise-mode differential \
     --closed-book --config-path config.yaml
   ```

   - 단언문이 있고 정답이 없는 항목은 판정으로만 채점할 수 있습니다. 평가기를 기본값으로 두면
     (`--evaluators`도 `evaluation.enabled_evaluators`도 주지 않으면) 실행이 그 항목들을 위해
     `assertion` 평가기를 더하고 WARNING으로 알립니다. 평가기를 직접 고르려면 지정하세요.
   - `assertion_recall`은 항목의 긍정 단언문 가운데 답변이 뒷받침하는 비율(시도의 절반 넘게
     그렇다고 판정한 단언문만 셈), `assertion_contradiction_rate`는 답변이 반박하는 비율,
     `negative_assertion_violation_rate`는 부정 단언문을 답변이 말한 비율입니다. 판정 모델이
     실패하면 지표는 0이 아니라 실패로 남습니다. 다른 지표처럼 게이트를 걸 수 있습니다:
     `--fail-if "assertion/assertion_recall:ci_high<-0.02"`.
   - `--pairwise-mode differential`은 빠른 계층 모델(`models.roles.pairwise_overlap`)에게 두
     답변이 함께 말하는 문장과 한쪽만 말하는 문장을 나누게 한 뒤, 한쪽만 말하는 문장만
     판정합니다. 이 분할은 답변을 정해진 자리 순서로 읽고, 분할 모델은 한쪽 자리를 선호합니다
     (A/A 쌍에서 후보가 늘 두 번째일 때 0.645, 바꾸면 0.52). 그래서 쌍마다 두 자리 순서로 모두
     나누고, 각 분할을 두 순서로 판정해 두 자리의 승률을 평균합니다. `slots`는 자리별 승률과
     그 차이(`slot_effect`, 보고서의 "Split slot effect" 표)를 보여 주며, 이 값은 0에 가까워야
     합니다. 쌍마다 빠른 모델 호출 두 번과 판정 호출 네 번이 듭니다. 이 호출의 출력 상한은 실행하는
     추론 강도(`evaluation.judge_effort`, 없으면 빠른 계층의 강도)의 사고 예산에
     `models.default_max_output_tokens`를 더한 값이므로, 추론 강도를 높여도 옮겨 적는 문장의
     여유는 줄지 않습니다.
   - `--closed-book`은 `closed_book` 비교군을 더합니다. 답변 모델이 검색 없이 모든 질문에
     답하므로, 이를 이기지 못하는 전략은 모델이 이미 아는 것을 재고 있는 셈입니다. 비교
     결과에는 "(no retrieval)"로 표시하고 게이트에서는 제외하며, 검색·컨텍스트 지표는 빈
     출처 목록으로 채점됩니다.

## 저장한 결과로 비교 다시 만들기, 다시 판정하기, 게이트

`run-eval --from-results <dir|files>`는 이전 실행이 저장한 파일(`evaluation_results_*`와 그 옆의
`evaluation_reports_*`, `evaluation_summary_*`. 기본값인 `evaluation.save_detailed_results:
true`일 때 저장됨. 디렉터리는 그 실행 하위 디렉터리까지 읽음)로 질의에 답하거나 저장소를 열지 않고 비교를 다시 만듭니다. 실행을 전략별로
묶어 가장 오래된 실행이 나열한 순서로 비교하므로(`--search-strategy`를 주면 그 전략을 그 순서로
비교), 중간에 멈춘 비교는 빠진 전략만 같은 디렉터리에 같은 `--repeats`로 실행한 뒤 다시 만들면
끝납니다. 이렇게 만든 차이는 중단 없이 실행한 비교와 같습니다. 단, 이렇게 하려면 실행이
끝날 때마다 저장하는 `--run-order sequential`로 실행해야 합니다. 번갈아 답하는 비교는 모든
실행이 함께 끝나므로 도중에 멈추면 저장된 실행이 없습니다. 실행이 모두 사라진 전략은
`--repeats N`으로 다시 실행하고, 반복 일부가 저장된 전략은 빠진 반복만 실행하거나(남은 횟수를
`--repeats`로 실행하고 `--pool-runs`로 다시 만들기. 아래 참고) 그 전략의 일부 파일을 지운 뒤
N번 모두 실행하세요.

```bash
# naive 실행 중에 멈춤(--run-order sequential --repeats 3으로 실행): naive만 같은
# 디렉터리에 같은 --repeats로 실행하고 두 실행 하위 디렉터리로 다시 만들기.
run-eval --data-path eval.json --search-strategy naive --repeats 3 --output-directory out/
run-eval --from-results out/ --output-directory out/

# 저장한 답변을 다른 판정 모델로 다시 판정(답변 호출 없음).
run-eval --from-results out/ --pairwise-judge --judge-model <judge-model-id>

# 저장한 답변을 이 버전의 평가기(와 새로 만든 데이터셋의 정답)로 다시 채점해
# --output-directory에 새 실행으로 저장.
run-eval --from-results out/ --rescore new_eval.json --output-directory rescored/

# CI: 이전 실행과 비교해 뒷받침되는 성능 저하가 있으면 실패.
run-eval --data-path eval.json --search-strategy local \
  --baseline-results ci/previous/ --output-directory ci/current/ \
  --fail-if "answer_match/token_f1:ci_high<-0.02" \
  --fail-if "usage/total_tokens:mean_delta>500"
```

- **보관한 기록.** 기록은 실행할 때의 설정 없이 다시 만들어집니다. `models.prices`가 없으면 저장된
  비교(실행 옆의 `evaluation_comparison_*.json`)가 `cost.prices`에 남긴 가격으로 계산하고(다른
  `models.prices`를 주면 그 가격으로 계산하며 USD가 바뀐다고 경고합니다), 파일은 gzip으로 압축해
  둘 수 있습니다(`evaluation_results_*.json.gz` 등 세 파일 모두. 두 형태로 둔 실행은 한 번만
  읽습니다). 결과를 gzip으로 압축한 2026-12-04 기록은 비교의 숫자 1,941개가 모두 같게 다시
  만들어집니다. `scripts/pack_evidence_record.py`는 이런 기록을 `<name>.tar.gz` 하나(실행,
  비교, `record.json` 색인. 공개 벤치마크만)로 묶으며, 공개하는 근거 기록이 이 형태입니다
  ([기본값과 근거(영문)](../concepts/defaults-and-evidence.md#how-the-measurements-were-run)).
- **합치기.** 한 전략의 저장된 실행들은 `run-eval` 한 번이 같은 설정으로 답했을 때만 그
  전략의 반복입니다. 여러 번 실행한 결과(`run_id`가 여러 개. `run_id`를 기록하기 전에 저장한
  실행은 `--repeats`보다 실행이 많을 때)나 설정(질의 플래그, 구성 해시, 코드, 인덱스, 답변
  모델)이 다른 실행이 섞이면 거부합니다(종료 코드 2). 실행 하위 디렉터리 하나를 가리키거나
  결과 파일을 나열하고, 그래도 합치려면 `--pool-runs`를 주세요(무엇이 섞였는지 경고합니다).
- **다시 판정하기.** `--from-results`와 `--pairwise-judge`를 함께 쓰면 저장한 답변을 다시
  판정합니다. `--judge-model`은 그 실행의 판정 모델을 정합니다.
- **다시 채점하기.** `--rescore`는 저장된 점수로 비교하는 대신 저장한 답변을 이 실행의
  평가기(`--evaluators`, `evaluation.answer_span`, 인용 지표, 다시 호출하는 판정 모델)로 다시
  채점합니다. 정답은 답변과 함께 저장된 것을 쓰고, `--rescore DATASET`이면 그 데이터셋의
  정답을 질의 ID로 짝지어 씁니다(질문이 같아야 함). 다시 채점한 실행은 이 실행의 디렉터리에
  저장하며, 매니페스트는 답변한 실행의 내용을 유지하고 다시 채점한 기록(`rescored`)을 더합니다.
  `answer_span: extracted`에서는 이 실행과 같은 스팬 모델, 노력 수준, 스팬 프롬프트로 스팬을
  추출한 실행(`answer_scoring`)이면 저장된 스팬으로 채점하고 스팬 호출을 하지 않습니다. 스팬
  모델의 스팬은 호출마다 달라지므로(같은 설정으로 답변 560개의 스팬을 다시 추출하자 exact match
  19개와 token F1 42개가 바뀌고 token F1 차이가 유의해졌습니다) 추출한 스팬의 exact match와
  token F1에는 그 잡음이 들어 있고 `answer_contains`에는 없습니다. 스팬 설정이 다르면 다시
  추출하고 WARNING을 남깁니다.
- **Amazon Bedrock Evaluations로 내보내기.** `--from-results`와 함께 `--export bedrock-rag`를 주면
  저장한(또는 다시 채점한) 실행마다 자체 추론 응답을 가져오는 retrieve-and-generate RAG 평가
  작업의 JSON Lines 데이터셋도 씁니다(`bedrock_rag_<strategy>_<stamp>.jsonl`. JSON 결과의
  `files.exports`에 나옵니다). 답한 질문마다 질문, 정답이 있으면 정답, 답변, 답변 모델, 읽은 구절이
  들어가며 구절 이름은 출처 ID이고 지식 기반 식별자는 `unified-kg-rag:<strategy>`입니다. 실패했거나
  빈 답변은 뺍니다. 작업 하나가 파일 하나를 평가하며, 내보내기는 모델도 AWS API도 호출하지 않습니다.
- **기준 실행.** `--baseline-results`는 각 전략을 이전 실행의 같은 전략(`baseline:<strategy>`)과
  비교합니다. 기준 실행은 같은 `--repeats`로 만드세요. 실행마다 하위 디렉터리에 따로
  저장되며, 한 전략을 여러 번 실행한 결과가 든 기준 디렉터리는 `--from-results`처럼
  거부합니다(`--pool-runs`).
- **채점 방식이 같아야 함.** exact match와 token F1이 답변을 다르게 읽은 실행
  (`evaluation.answer_span`, `answer_normalization`)은 답변을 생성하기 전에 거부합니다(종료
  코드 2). 데이터셋이 다른 실행은 경고하고 공통 질의 ID만 짝짓습니다.
- **게이트.** `--fail-if <measure>:<stat><op><value>`(여러 번 지정 가능)는 비교한 전략의
  짝지은 차이가 조건을 만족하면 종료 코드 1로 끝냅니다. `ci_high<-0.02`는 질의 표본이
  뒷받침하는 성능 저하일 때만 실패합니다. 그 측정값의 차이가 없는 전략도 실패하고, 짝지은
  질의가 10개 미만인 차이(짝 하나면 구간의 폭이 0입니다. 30개 안팎보다 적으면 부트스트랩 구간이
  너무 좁아 잡음만으로 0을 벗어나는 비율이 5%가 아니라 최대 8-12%입니다)와 판정 모델이 두 쪽 답변에서 채점하지
  못한 횟수가 다른 지표(`strategies.<s>.failed_metrics`. 그 질의는 짝을 이루지 못합니다)도
  실패합니다. 전략 두 개 이상이나 `--baseline-results`가 필요합니다.
- **게이트 개수.** 비교한 전략마다 게이트 하나하나가 별개의 검정입니다. `ci_high<0` 게이트는
  잡음만으로도 실행의 약 2.5%에서 실패하므로, 비교 전략 k개와 그런 게이트 m개면 문제없는
  변경도 최대 k × m × 2.5%의 확률로 실패합니다(전략 3개 × 게이트 4개면 최대 30%). 미리 정한
  측정값 몇 개만, 여유를 두고(`<0`이 아니라 `ci_high<-0.02`) 게이트로 걸거나, 비교한 전략과
  지표 수를 반영한 보정 통계량으로 거세요:
  `--fail-if "answer_match/token_f1:adjusted_ci_high<-0.02"`(`adjusted_ci_low`, `p_value`,
  `adjusted_p_value`도 가능).

전체 규칙(경고마다 비교하는 항목, 비용 게이트가 실패하는 경우)은
[Evaluation output: Rebuilding and gating rules](../reference/evaluation-output.md#rebuilding-and-gating-rules)(영문)에
있습니다.

## 골든 지표(CI 회귀 게이트)

기본값, 융합 규칙이나 그래프 구성을 바꾸면 검색 품질이 떨어져도 단위 테스트는 모두 통과할
수 있습니다. `golden-metrics` CI 작업은 모델이나 AWS 없이 이런 변화를 잡습니다. 저장소의
합성 말뭉치를 내장 SQLite 저장소에 결정적인 가짜 모델로 수집하고, 모든 전략과 모든
`--search-type`(`hybrid`, `lexical`, `vector`)으로 `run-eval`을 실행해 LLM이 필요 없는
평가기(`retrieval`, `answer_match`, `graph_aware`)로만 채점합니다. 모든 점수와 답변마다의
지문(fingerprint)이 커밋된 기준선 `tests/fixtures/golden_metrics.json`과 같아야 합니다.

- **데이터.** `structural` 벤치마크(`prepare-benchmark structural --size small --seed 0`,
  실행할 때 생성, 질문 42개), 그 깊은 변형, `tests/fixtures/bridge_corpus.py`의 영어, 한국어,
  일본어, 중국어 다리(bridge) 질문(언어마다 하나, 두 사실의 인물을 모두 인용한 단락만 답을
  담음)입니다. 깊은 사례는 `medium` 세계(텍스트 단위 128개, 엔터티 88개)에서 구성원이 5개를
  넘는 커뮤니티를 나누므로 커뮤니티 계층의 깊이가 -1에서 2까지 있고, RAPTOR 트리는 두 수준이며
  트리 검색이 읽는 것보다 잎이 많습니다. 템플릿과 분할마다 첫 질문(24개)을 `hybrid`로만
  실행합니다. 증분 사례는 같은 세계를 글리닝(gleaning)을 켜고(2라운드, 첫 공급사의 텍스트
  단위에서는 1라운드가 제품 하나를 더하고 2라운드가 실패하므로 글리닝 전 추출을 유지) 구성한
  뒤, 저장된 리포트에서 `min_cut_depth`를 지우고(0.3.0이 쓴 그대로), 공급사 문서 12개를
  더하고(클러스터 4개, 더 거친 커뮤니티 2개) 문서 2개를 고치고 1개를 지우는 증분 수집을 한 번
  실행한 다음, 같은 24개 질문을 `hybrid`로 답합니다. 델타 병합, 제거의 스트립과 리포트 갱신,
  두 릴리스의 리포트가 섞인 저장소에서의 전역 검색을 거칩니다.
- **모델.** `FakeOllama`가 콘솔 데모의 응답기로 답합니다. 추출은 말뭉치의 이름을 찾고,
  답변은 질문과 겹치는 단어가 가장 많은 맥락 문장입니다. 전략마다 고유한 단계도 질문으로
  답합니다. LightRAG의 상위 키워드는 질문에서 이름을 뺀 단어이고, 보고서의 관련성 등급은 그
  보고서에 있는 질문 단어의 수이며, 반복(iterative) 제어기는 가장 가까운 맥락 문장이 언급한
  다음 엔터티를 검색할 때까지 그 엔터티를 요청하고, DRIFT의 프라이머와 액션은 각각 그런 엔터티
  하나를 후속 질문으로 냅니다. 기대 답을 보고 고른 답은 없습니다. 임베딩은 단어와 한글, 가나,
  한자 바이그램을 해시합니다. 재순위화는 꺼 두므로 채점하는 순위는 검색 자체의 순위입니다.
- **지문.** 대부분의 전략에서 검색 지표가 1.0에 가까워 순위나 맥락이 바뀌어도 평균은 그대로일
  수 있습니다. 그래서 답변마다 순위가 매겨진 출처의 다이제스트와, 읽은 맥락과 쓴 답의
  다이제스트를 고정합니다. 실패하면 질문과 둘 중 무엇이 바뀌었는지 알려 줍니다.
- **기본값이 꺼진 설정.** 깊은 사례는 `global`을 두 번 더 실행합니다.
  `search.global_search.use_dynamic_selection`을 켠 실행과, 커트가 깊이 0 위의 더 거친 수준으로
  내려가도록 `max_reports_per_level`을 4로 둔 실행입니다. 증분 사례도 이 제한한 `global`을
  실행하며, 거기서는 깊이 0에서 멈춰야 합니다.
- **분할.** 게이트는 structural 벤치마크의 `test` 절반과 분할하지 않은 bridge 데이터 전체를
  비교합니다. `tune` 절반의 차이는 출력만 하고 작업을 실패시키지 않습니다. 개발용이기
  때문입니다([한쪽 절반으로 고르고 다른 절반으로 보고하기](#한쪽-절반으로-고르고-다른-절반으로-보고하기) 참고).
- **정확히 같아야 함.** 실행은 결정적입니다. `PYTHONHASHSEED` 값을 바꿔도, 코어 1개, 2개,
  8개에서도, OpenBLAS를 AVX2 커널로 강제해도 점수가 같았습니다. 소스 범위(source scope)를
  고정하므로 문서 ID와 동점 점수의 순서가 임시 디렉터리에 따라 달라지지 않습니다. 차이가 있으면
  파이프라인이 바뀐 것이므로 허용 오차를 두지 않습니다.
- **측정하지 않는 것.** 답변 품질입니다. 가짜 답변은 추출식이므로 프롬프트 변경은 실제 모델로
  실행해야 드러납니다. 답변이 읽지 않는 것, 즉 재구축 사유와 강제 종료된 실행이 재개를 위해 남기는
  노트도 측정하지 않습니다(충돌·강제 종료 테스트 `tests/integration/test_ingestion_crash.py`가
  고정합니다).

로컬에서 실행하기(코어 1개로 약 4분, `-n`이 사례, 검색 유형, 분할마다 하나인 22개 테스트를
나눠 실행):

```bash
GOLDEN_METRICS=1 uv run pytest tests/integration/test_golden_metrics.py -n 4
```

의도한 변경이면 기준선을 다시 만들어 변경과 함께 커밋하세요. 스크립트가 바뀐 점수를 모두
출력하고, 풀 리퀘스트에서는 기준선의 diff로 보입니다.

```bash
uv run python scripts/gen_golden_metrics.py
```

변경을 의도했을 때만 다시 만드세요. 실패한 작업을 통과시키려고 diff를 읽지 않고 다시 만들지
마세요.

# 설정

> 🇬🇧 English version: [configure.md](./configure.md)

템플릿으로 설정 파일을 만들고 모든 CLI에 `--config-path config.yaml`로 지정하세요.

```bash
cp config-template.yaml config.yaml
```

설정 파일에는 바꿀 키만 적고, 나머지 키는 기본값을 유지합니다. 모든 키의 타입, 기본값,
설명은 코드에서 생성한 [설정 레퍼런스](../reference/configuration.md)(영문)에, 대부분의 배포가 설정하는 키는
그 짧은 [필수 항목](../reference/configuration-essentials.md)(영문) 페이지에 있고, 이 문서에서는 표
한 줄로 설명하기 어려운 내용을 다룹니다. 모델 선택은 모델 카탈로그의
[모델 선택 참고 사항](../reference/models.md#model-selection-notes)(영문), 질의와 답변 검사는
[가드레일](./guardrail.md)(영문), 추적은 [관측성](./observability.md)(영문)에 있습니다.

## 설정을 읽는 순서

뒤 단계가 앞 단계를 덮어씁니다.

1. **내장 기본값**(`unified_kg_rag/domain/models/config/`). `--config-path` 없이
   실행하면 CLI는 이 기본값에 환경 변수만 적용합니다.
2. **`backend` 프리셋**: `backend: local`(또는 `--backend local`)은 파일과 환경 변수가
   지정하지 않은 모든 키에 로컬 공급자와 저장소를 채웁니다([로컬 모드](./local-mode.md), 영문).
3. **YAML 파일**. 값이 딕셔너리인 키(예: `logging.library_levels`)는 기본 딕셔너리와
   병합되지 않고 통째로 대체됩니다.
4. **환경 변수**([아래](#환경-변수로-덮어쓰기)).
5. **공급자 플래그**(`--backend`, `--llm-provider` 등). `--backend`를 바꾸면 이전
   프리셋이 채운 값만 사라지고 사용자가 지정한 값은 남습니다.

명령이 어떤 설정으로 실행될지 보려면 그 명령에 `--show-config`를 붙입니다(공급자 플래그를 받는
모든 CLI). 비밀값을 가린 실제 설정을 출력하고 실행하지 않은 채 종료 코드 0으로 끝납니다.
`--origin`을 함께 주면 어느 계층이 지정했거나 기본값과 다른 설정마다 그 값이 온 계층을
붙여 출력합니다: `flag`, `env <variable>`, `file <path>`, `preset backend=<backend>`, 또는
`derived`(파일 디렉터리를 기준으로 푼 경로). 명령이 `--output-format json`을 받으면 같은 내용을
JSON으로 출력합니다. 모든 CLI가 출력하는 문서 형식 그대로 `version`, `status`, `exit_code`와 함께
`config`(`--origin`이면 `key`, `value`, `origin` 목록인 `settings`)를 담습니다.

```bash
run-ingestion --config-path config.yaml --show-config --origin
# processing.max_concurrency = 20  (preset backend=local)
# search.reranking.top_k = 7  (env UKR__SEARCH__RERANKING__TOP_K)
```

모든 계층은 합친 뒤 함께 검증하므로, 파일에는 로컬 임베딩 모델만 적고 `backend: local`은
플래그나 환경 변수로 줄 수 있습니다. 오류는 그 원인이 된 계층을 알려 줍니다. 타입이나 값이 틀린 경우(`Configuration validation error: ...`. 숫자
설정은 유한한 값이어야 하므로 `.inf`, `.nan`과 `UKR__` 변수의 `inf`는 거부하며, 선택 한도를
없애려면 `null`을 씁니다),
올바른 YAML이 아닌 파일, 존재하지 않는 `--config-path` 파일, 알 수 없는 키(파일이나
`UKR__` 변수)는 사용법 오류(종료 코드 2)입니다. 철자가 틀린 키는 아무 표시 없이 설정을
기본값으로 남기므로 알 수 없는 키를 거부하며(Python의 `Config.model_validate`도 거부합니다),
`--allow-unknown-keys`(`get_config`에서는 `allow_unknown_keys=True`)를 주면 키마다 WARNING을
남기고 그 키를 버립니다. 위치가 바뀐 키는 대신할 키를
알려 주며 실패합니다([Moved keys](../reference/configuration.md#moved-keys), 영문).
불러오기는 되지만 아무 효과가 없는 설정은 WARNING으로 알립니다. 설정한 제공자가 읽지 않는
제공자 설정(Bedrock 모델에서 `providers.llm.temperature`, 로컬 모델에서 Bedrock 모델 설정,
`providers.rerank.kind: none`에서 `models.rerank`)과, 아무것도 읽지 않는 곳에 기본값이 아닌 값으로 준
설정입니다. 꺼진 블록 아래의 설정(`processing.gleaning.enabled: false`일 때
`processing.gleaning.max_rounds`)이나, 이를 고르는 설정이 꺼진 설정(`processing.deduplicate` 없이
`processing.deduplicate_similarity_threshold`)이 여기에 해당합니다. 단계 캐시의 키도 같은 규칙으로
이 설정을 뺍니다.

재시도는 `retry` 섹션 하나에서 호출자별 프로필로 설정합니다. `model`(Bedrock 임베딩과
질의 시점 호출), `ingestion_item`(수집 LLM 항목), `model_server`(OpenAI 호환 서버나
Ollama), `graph_store`(Neptune·Gremlin 인덱서 요청), `query_store`(OpenSearch·Neptune·Gremlin 질의 읽기),
`bulk_item`(OpenSearch 벌크 항목), `registry_batch`(DynamoDB 문서 상태 배치)가 있습니다.
프로필마다 `max_attempts`, 백오프(`base_delay_seconds`, `max_delay_seconds`, `jitter`)와
실행 시간 한도(`max_total_seconds`)를 정하고, 지정하지 않은 키는 그 프로필의 기본값을
유지합니다. `judge_max_attempts`는 RAGAS 평가 모델의 시도 횟수입니다. 시도 횟수는 모두 첫
시도를 포함하며, `1`이면 재시도하지 않습니다. 두 호출자는 클라이언트도 시도마다 자체 재시도를 하고, 그
횟수는 곱해집니다. `retry.model.client_max_attempts`(6)는 수집·평가용 Bedrock 호출 하나에 botocore가
보내는 요청 수이고(질의 호출은 `search.model_max_attempts`), `retry.bulk_item.client_max_attempts`(6)는
OpenSearch 인덱싱 클라이언트의 요청 수입니다. 다른 프로필에는 이 키가 없습니다. 이전 설정의 평면 키(`retry.max_attempts`,
`retry.base_delay_seconds`, ...)는 지원 중단(deprecation) WARNING과 함께 각 키가 맡던 모든 프로필에
그대로 적용됩니다([Deprecated keys](../reference/configuration.md#deprecated-keys), 영문). 프로필 키로
바꾸세요.

```yaml
retry:
  ingestion_item:
    max_attempts: 8        # 스로틀링된 Bedrock 할당량을 더 오래 기다림
```

## 대부분의 실행에서 바꾸는 설정

| 키 | 기본값 | 바꿀 때 |
|---|---|---|
| `aws.region_name` | `"us-west-2"` | 저장소가 다른 리전에 있을 때(`aws.bedrock.region_name`이 없으면 Bedrock도 따름) |
| `aws.neptune.endpoint`, `aws.opensearch.endpoint` | `null` | AWS에서는 항상(CDK 스택이 주입함) |
| `providers.doc_status.enabled` | `false` | [증분 인덱싱](../guides/incremental.ko.md) |
| `models.default`, `models.fast` | Claude Sonnet 5.5, Claude Haiku 5.5 | 다른 모델([참고 사항](../reference/models.md#model-selection-notes), 영문) |
| `processing.max_concurrency` | `40` | `ThrottlingException` 재시도가 보이면 낮추고, 할당량이 허용하면 높임 |
| `processing.graph_extraction.entity_types` | 일반 유형 7개 | [도메인 적응](./domain-adaptation.ko.md#엔티티-유형) |
| `processing.translation.target_language` | `"en"` | 코퍼스나 답변 언어가 다를 때([다국어 코퍼스](./multilingual.ko.md)) |
| `processing.claim_extraction.enabled` | `false` | `local` 검색에 주장을 넣을 때(텍스트 단위마다 LLM 호출 1회 추가) |
| `processing.document_parsing.namespace` | `null`(`default`) | 코퍼스나 테넌트 분리([네임스페이스](../concepts/scopes-and-namespaces.ko.md#네임스페이스)) |
| `indexing.methodologies` | `[graphrag, lightrag]` | 한 방법론이 읽는 것만 만들 때. `[lightrag]`는 커뮤니티 리포트를 호출하지 않음([방법론 프로필](./ingest.ko.md#방법론-프로필)) |
| `graph.community_detection.enabled` | `true` | `false`면 `indexing.methodologies: [lightrag]`처럼 커뮤니티를 만들지 않음(GraphRAG 전략에는 필요) |
| `providers.rerank.kind` | `bedrock` | `none`: 리전에 재순위화 모델이 없거나 재순위화를 쓰지 않을 때 |
| `search.token_manager.max_context_tokens` | `30000` | 컨텍스트를 늘리거나 비용을 줄이려고 줄일 때([컨텍스트 예산](../concepts/retrieval.ko.md#컨텍스트-예산)) |
| `indexing.reset` | `false` | 코퍼스 전체로 저장소를 다시 만드는 한 번의 실행(격리된 문서는 건너뜀) |
| `aws.bedrock.guardrail.identifier` | `null` | 질의와 답변 검사([가드레일](./guardrail.md), 영문) |
| `observability.enabled` | `false` | OpenTelemetry 트레이스([관측성](./observability.md), 영문) |

## 환경 변수로 덮어쓰기

모든 설정 키는 `UKR__` 뒤에 키 경로를 붙인 환경 변수로 지정할 수 있습니다. 경로의
마디 사이에는 밑줄 두 개를 쓰고 대소문자는 가리지 않습니다.
`UKR__AWS__NEPTUNE__ENDPOINT`는 `aws.neptune.endpoint`를 지정하며, 자유 형식 매핑
다음 마디는 그 매핑의 키를 가리킵니다(`UKR__INDEXING__OPENSEARCH__LANGUAGE_ANALYZERS__KO`).
환경 변수는 설정 파일과 기본값보다 우선합니다. 값은 파일에 같은 값을 쓴 경우처럼
변환하고 검증합니다(불리언은 대소문자 구분 없이 `true`/`1`/`yes`/`on` 또는
`false`/`0`/`no`/`off`, 목록이나 매핑은 JSON, 예:
`UKR__SEARCH__AUTO_ROUTABLE_STRATEGIES='["local", "mix"]'`, null이 될 수 있는 키에서 `null`은 값 없음이라
`UKR__MODELS__FAST=null`은 파일이 설정한 `models.fast`를 지웁니다. 다른 키에서는 `null`이라는 문자열입니다). 값이 잘못되었거나 어떤
키도 가리키지 않는 `UKR__` 변수는 그 변수를 밝힌 사용법 오류(종료 코드 2)이며,
`--allow-unknown-keys`를 주면 알 수 없는 변수는 WARNING만 남깁니다. 지원 중단된 변수는
WARNING과 함께 그 변수를 대체한 키로 읽습니다. 대체한 키의 변수와 함께 다른 값으로 설정하면
한 파일에 옛 키와 새 키를 함께 쓴 경우처럼 두 변수를 밝힌 사용법 오류입니다.

- `AWS_PROFILE`과 `AWS_REGION`은 파일이 `aws.profile_name`과 `aws.region_name`을
  지정하지 않았을 때만 그 값을 채우므로, 셸이 `AWS_REGION`을 내보내도(SSO 도우미와
  CloudShell이 그렇게 함) 파일에 적은 리전은 바뀌지 않습니다. 이때
  `aws.bedrock.region_name`이 `null`이면 `AWS_REGION`이 Bedrock 호출 리전도 정합니다.
  `AWS_DEFAULT_REGION`은 읽지 않습니다.
- `UKR_PLUGINS`는 CLI가 설치된 `unified_kg_rag.plugins` 진입점(entry point) 대신 불러올
  플러그인 모듈을 지정합니다([Loading plugins](./extend.md#loading-plugins), 영문).
- `UKR_SOURCE_DIRECTORY`, `UKR_PIPELINE_ID`(설정 키가 아니므로 밑줄 하나)와
  `UKR_METRICS_ENVIRONMENT`는 `run-ingestion`이 읽습니다([CLI 레퍼런스](../reference/cli.md#run-ingestion), 영문).
  CDK 태스크가 받는 변수는
  [`iac/README.md`](../../iac/README.md#2-build-and-push-the-app-image)(영문)에 있습니다.
- CLI는 python-dotenv로 현재 작업 디렉터리의 `./.env`만 읽고 상위 디렉터리의 파일은
  찾지 않습니다(그러지 않으면 `AWS_PROFILE`을 설정한 `~/.env`가 모르는 사이에 계정을
  바꿀 수 있음). 이미 설정된 변수가 우선합니다. 패키지를 가져오는 것만으로는 `.env`를
  읽지 않고 `os.environ`을 바꾸지 않으므로, Python 코드에서는 직접 읽습니다
  (`get_config()` 전에 `dotenv.load_dotenv()`).

> **LangSmith 추적은 내용을 업로드합니다.** `LANGSMITH_TRACING=true`(또는
> `LANGCHAIN_TRACING_V2=true`)이면 LangChain은 프롬프트, 검색된 본문, 모델 출력을 포함해
> 추적한 실행을 모두 LangSmith로 보냅니다. CLI는 시작할 때(`setup_logging`에서)
> WARNING을 남기지만 끄지는 않으므로, 기밀 코퍼스로 실행하기 전에 이 변수를 해제하세요.

## 로그에 남는 내용

`INFO` 이상에서 사용자 텍스트와 코퍼스 텍스트는 길이, 개수, ID, 항상 같은 짧은
해시(`query: len=42 sha=1a2b3c4d`)로만 기록합니다. 질의 원문, 다시 쓴 질의, 엔티티
이름, 모델 원본 출력은 `DEBUG`에서만 기록합니다. 모델 제공자나 라이브러리의 텍스트가 담길
수 있는 오류(단계가 흡수한 모델 호출 오류, 저장소 쓰기 오류, 어느 화면에서든 질의의 예기치
않은 실패)는 `INFO` 이상에서 무엇인지로만 기록합니다. 유형, 서비스 오류 코드와 HTTP
상태(`ClientError ThrottlingException, HTTP 429`), OS 오류나 디코딩 오류면 errno와
경로 또는 위치(`PermissionError [Errno 13] Permission denied: '/exports'`), 메시지의
다이제스트, 발생 위치(유형 연쇄와 `file:line` 프레임)를 남기고 메시지는 남기지 않습니다.
텍스트와 traceback은 `DEBUG`에서만 기록합니다. 저장소나 모델에 닿지 않는 경우, 제한 시간
초과, 거부, 패키지가 직접 만든 메시지(원인으로 이름 붙인 단계 실패)는 텍스트와 함께
기록합니다. 예기치 않은 오류를 감싼 메시지(실패한 작업과 잡은 오류의 이름)는 그 오류의 발생
위치도 함께 남깁니다. 라이브러리 자체 레코드(ragas의 실패한 평가 작업, `langchain_aws`의 실패한
호출)는 `INFO` 이상에서 로거, 수준, 메시지 템플릿을 유지하고 인자와 traceback은
다이제스트로 바꿉니다(uvicorn 시작 로그는 주소를, 접근 로그는 경로를 남기되 쿼리 문자열은 뺍니다). 라이브러리의
Python 경고는 범주와 코드 위치로 기록하고 텍스트는 다이제스트로 바꿉니다.
`logging.library_levels`에서 `DEBUG`로 둔 라이브러리는 모두 기록합니다. 패키지가 감싼
저장소 오류는 저장소의 응답 대신 패키지가 붙인 맥락으로 보여 주고 기록합니다(`Failed to
download 's3://bucket/eval.json': ClientError AccessDenied, HTTP 403`). 파일 경로(코퍼스
파일, 내보낸 파일, 캐시)는 `INFO` 이상에도 남습니다. stderr에 직접 쓰거나 메시지 템플릿에
텍스트를 넣는 라이브러리는 거르지 못하므로 `logging.library_levels`에서 수준을 정하세요.
`DEBUG` 로그(`logging.level: DEBUG`, `UKR__LOGGING__LEVEL=DEBUG`, 모든 CLI의
`--log-level DEBUG`. `run-rag --verbose`는 결과를 더
자세히 출력할 뿐 로그 수준은 바꾸지 않음)와 `logging.library_levels`에서 `DEBUG`로 둔
라이브러리(`botocore`는 요청 본문을 기록함)에는 사용자 데이터와 코퍼스 데이터가 들어 있다고
보세요.

CLI의 결과 출력은 로그 레코드가 아니며 코퍼스와 모델 텍스트를 담습니다. `run-ingestion`의
패널(엔티티 이름, 커뮤니티 제목과 요약, 클레임), `run-rag`의 답변과 출처, `run-eval`이
저장한 결과가 그렇습니다. 출력, JSON 상태의 `error`, 단계가 기록한 `error_message`(실행의
`pipeline_metadata.json`과 S3 체크포인트), 실패한 답변의 결과에 담기는 오류 텍스트는 위
규칙을 따릅니다. 예기치 않은 실패의 텍스트는 오류 유형과 "The call failed with an
unexpected error ...; the log has the details"로 바꾸고, 연결 장애의 텍스트는 그대로
둡니다. AWS에서는
CDK 작업이 stdout과 stderr를 구조화된 레코드와 같은 CloudWatch 로그 그룹으로 보내므로, 이
로그 그룹의 접근은 코퍼스와 같은 수준으로 통제하세요.

모든 CLI는 `--log-level`(`logging.level`보다 우선)과 `--version`을 받습니다.
`--output-format text`에서는 `logging.log_format`을 지정하지 않으면 콘솔 로그가 일반 텍스트
줄로 나옵니다(CDK 작업은 CloudWatch용 JSON 레코드인 `structured`를 지정). `--output-format
json`에서는 stderr에 JSON 레코드로 나옵니다.

`logging.log_to_file: true`로 두면 CLI는 `logging.log_file_path`(`logs/log.txt`,
날짜별 `log_YYYYMMDD.txt`, 작업 디렉터리 기준이라 그 디렉터리에 쓸 수 있어야 함)에도
씁니다. 기본값은 꺼짐입니다. 라이브러리로 쓰면 패키지는 핸들러를 설정하지
않으며, 호스트의 로깅 설정이 적용되고 구조화된 필드(`pipeline_id`, `trace_id` 등)는
로그 레코드의 속성으로 들어갑니다.

## S3 캐시 암호화

`aws.s3.encryption.encryption_type: BUCKET_DEFAULT`는 암호화 헤더를 보내지 않으므로
버킷 기본 암호화가 적용됩니다(CDK 스택의 `use_cmk=true`면 CMK이며, `AES256`을 강제하면
이 키를 우회함). SSE-KMS 버킷을 재사용하면 쓰기 주체에 그 키의 `kms:GenerateDataKey`와
`kms:Decrypt` 권한이 필요합니다.

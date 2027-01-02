# MCP 서버

> 🇬🇧 English version: [mcp.md](./mcp.md)

`run-mcp-server`는 수집한 인덱스 하나를 읽기 전용
[Model Context Protocol](https://modelcontextprotocol.io)(MCP) 도구로 에이전트에
제공합니다. MCP를 쓰는 에이전트(IDE 어시스턴트, Strands·LangGraph 같은 프레임워크로
만든 에이전트, Amazon Bedrock AgentCore에서 실행하는 에이전트)는 이 패키지의 Python
API 없이도 인덱스를 검색하고, 질문하고, 그래프를 따라갈 수 있습니다. 서버는 아무것도
쓰지 않습니다. 수집·삭제·메모리 도구가 없습니다. 계층 배치, 보안 판단 근거, 실패 유형은
[설계 문서](../design/surfaces.md#84-agent-access-the-read-only-mcp-server)(영문)에, 모든
플래그는 [CLI 레퍼런스](../reference/cli.md#run-mcp-server)(영문)에 있습니다.

## 설치와 시작

서버에는 `mcp` extra(공식 MCP Python SDK)가 필요합니다.

```bash
uv sync --inexact --extra mcp                # from a clone
pip install 'unified-kg-rag-on-aws[mcp]'     # from PyPI
pip install '<wheel file>[mcp]'              # from the wheel a GitHub release attaches
```

패키지는 Python 3.11.5–3.13에 설치합니다(uv 프로젝트는 `uv add` 전에 `uv init --python 3.12`로
만드세요. `uv add`는 패키지의 Python 상한을 확인하지 않습니다). extra가 없으면
`run-mcp-server`는 extra 이름을 알려 주고 종료 코드 2로 끝납니다.
서버는 `run-rag`와 같은 설정을 읽습니다. 저장소, 모델, 인덱스 네임스페이스
(`--namespace`, 없으면 `processing.document_parsing.namespace`. [질의](./query.ko.md)와
같음)입니다. 시작할 때 인덱스가 없는 네임스페이스를 서비스하면 경고하며, 그 네임스페이스에
대한 도구 호출은 `kg_describe_schema`를 빼고 수집하기 전까지 모두 실패합니다. 에이전트의 MCP 설정에서 서버를 자식 프로세스로 띄우고 표준 입출력으로
통신합니다(기본값인 `stdio` 전송). 대부분의 MCP 클라이언트는 다음과 같은 설정을 받습니다. pip로 가상 환경에 설치한 패키지라면
클라이언트가 환경을 활성화하지 않고 실행하므로, 그 환경의 `run-mcp-server`를 절대 경로로 지정합니다.

```json
{
  "mcpServers": {
    "unified-kg-rag": {
      "command": "/path/to/.venv/bin/run-mcp-server",
      "args": ["--config-path", "/path/to/config.yaml"]
    }
  }
}
```

저장소를 클론해 쓴다면 uv가 클론의 환경에서 실행하게 합니다.

```json
{
  "mcpServers": {
    "unified-kg-rag": {
      "command": "uv",
      "args": ["run", "--directory", "/path/to/unified-kg-rag-on-aws",
               "run-mcp-server", "--config-path", "/path/to/config.yaml"]
    }
  }
}
```

로그는 stderr로 나가고 stdout에는 프로토콜 메시지만 나갑니다. 클라이언트가 연결을
닫으면 0, SIGTERM이면 143, Ctrl-C면 130으로 끝납니다.

## 도구

| 도구 | 하는 일 | 모델 호출 |
|---|---|---|
| `kg_search` | 검색만 합니다. 질의(어느 언어든)에 대한 근거 콘텐츠를 최대 `top_k`개 돌려주며(항목 종류마다 전략 결과에서 차지하는 비율을 유지하고 그 종류의 상위 항목을 남깁니다. `tree`의 요약과 구절처럼 재순위화 모델이 함께 점수를 매긴 종류는 점수로 겨룹니다), `strategy`, `search_type`, `top_k`, `filters`는 `run-rag --mode search`와 같습니다 | 전략의 질의 처리, 질의 임베딩, 재순위화 |
| `kg_answer` | RAG 답변 전체와 답변 거절 필드(`abstained`, `abstention_reason`)를 먼저, 그다음 답변의 근거 레코드, `usage`, `cost_usd`. `records`: `cited`(기본값: 답변이 인용한 출처와 모델 작성 섹션. `global`이나 `drift` 답변처럼 하나도 인용하지 않으면 앞의 `mcp.uncited_records`개, `records_kept: top`), `all`(답변 모델이 본 모든 출처. 답변이 인용할 수 있는 모델 작성 섹션인 global 검색의 핵심 요점과 DRIFT의 중간 답변이 먼저), `none`. 실제 적용된 값은 `records_kept`. `degraded`는 답변이 빠뜨린 단계(부분 답변: 각 `step`, `reason`, `error_type`, `error_class`), `citations_unresolved`는 실패한 계보(lineage) 읽기, `uncovered_text_units`는 `global` 답변이 [보지 못한](../concepts/retrieval.ko.md#global이-보지-못하는-것) 텍스트 단위의 수입니다. 후속 질문이면 지금까지의 대화를 `history`로 넘깁니다(아래 참고) | 위의 호출, `history`가 있으면 후속 질문 재작성, 답변 생성 |
| `kg_get_entity` | `id`, `iri`, `name`으로 엔터티를 찾습니다(이름은 먼저 정확히 일치하는 것을 찾고(전략이 이름을 연결하는 방식대로 대소문자, 아랍어 알레프 형태, `ё`/`е` 차이는 무시), 없으면 가장 비슷한 이름을 찾고 `match: search`로 표시) | 없음 |
| `kg_neighbors` | 한 엔터티에서 `max_hops` 안에 있는 엔터티와 그 사이의 관계 | 없음 |
| `kg_get_chunks` | 다른 레코드가 가리키는 청크(텍스트 유닛) id(`chunk_id`, `text_unit_ids`)를 최대 `mcp.max_top_k`개 받아, 요청한 순서대로 각 청크의 텍스트, 문서, 계보를 돌려줍니다([아래](#레코드가-인용한-청크-읽기)) | 없음 |
| `kg_describe_schema` | 네임스페이스가 가진 방법론과 전략, 마지막 빌드, 다시 빌드해야 하는 이유(`rebuild`, [증분 인덱싱](./incremental.ko.md#재구축이-필요한-때)), 추출 스키마의 타입과 패턴, 필터 키, 서버 한도. 아무것도 수집하지 않은 네임스페이스는 `exists: false`(방법론과 전략 없음) | 없음 |

`kg_search`와 `kg_answer`는 `limits`도 받습니다. `deadline_seconds`, `max_model_calls`,
`max_input_tokens`는 그 호출에 한해 서버의 질의 한도(`search.query_timeout_seconds`,
`search.query_max_model_calls`, `search.query_max_input_tokens`)를 낮추기만 하고 올리지는
않습니다. 서버 자체의 한도는 `kg_describe_schema`가 `query_limits`로 알려 줍니다. 호출의
`deadline_seconds`에는 호출 슬롯을 기다리는 시간도 들어갑니다. 한도를 넘는 호출은 한도 이름(마감 시간이면
슬롯 대기를 포함해 설정한 초)이 들어간 메시지와 함께 `limit_exceeded`로 실패하거나,
들어가지 못한 단계를 빼고 답하며 그 단계를 `degraded`에 남깁니다. 답변 호출 자체가 들어가지
못하는 `kg_answer`는 답변을 거절합니다(`abstention_reason: query_limit`)
([질의 한도](./query.ko.md#모델-호출-수와-입력-토큰-한도)).
답변의 추론 강도(`effort`, `RAGInput.effort`)는 받지 않습니다. 한도와 달리 추론 강도는 호출의 비용과 지연을
늘릴 수 있어, 호출자에게 열려면 먼저 서버 쪽 상한이 필요합니다. 답변은 답변 모델에 설정한 강도를
씁니다([추론 강도](./query.ko.md#추론-강도)).

모든 도구에는 읽기 전용, 멱등(idempotent) 표시가 붙어 있습니다. 먼저
`kg_describe_schema`를 호출하세요. 네임스페이스가 실행할 수 있는 전략(`strategies`, 가지지 않은
전략은 `run-rag`처럼 거부됨), 그중 `auto`가 고르는 전략(`auto_routes`), 검색에 쓸 수 있는
필터 키를 알려 줍니다.

실패한 호출의 도구 오류는 SDK가 붙이는 `Error executing tool <name>: ` 뒤에 대괄호로 감싼
[오류 클래스](../reference/exit-codes-and-json.md#exit-code-2)(영문)를 담으며, 이 값이 분기에 쓸
안정된 키입니다. `[invalid_argument]`, `[invalid_filter]`, `[not_indexed]`,
`[index_not_found]`, `[timeout]`, `[content_refused]`(모델 제공자의 콘텐츠 필터가 질문을 거부함),
`[resource_exhausted]`(모델 처리 용량 부족: 나중에 다시 시도)는 호출자를 위한 메시지(바꿀 인자, 나중에 다시 할 호출)를,
`[store_unreachable]`, `[model_unreachable]`, `[configuration]`, `[failure]`는 엔드포인트 없이
오류 분류마다 정해진 메시지(연결할 수 없는 저장소나 모델 서버: 나중에 다시 시도, 서버 구성으로 처리할 수 없는
호출, 질의에 필요한 저장소 읽기가 실패해 컨텍스트를 찾지 못함, 그 밖의 예기치 않은 오류)를 담고, 자세한 내용은 서버 로그에 있습니다(장애는 텍스트, 예기치 않은 실패는 유형과
발생 위치이며 텍스트는 `DEBUG`). 그래서 에이전트가 다시 시도할 장애와 보고할 오류를
구분할 수 있습니다. 도구가 받지 않는 인자는 무시하지 않고 거부합니다
(`[invalid_argument] depth: Extra inputs are not permitted`. 모든 입력 스키마에
`additionalProperties: false`가 있습니다).

진행 상황을 요청한 클라이언트(호출의 `_meta`에 `progressToken`이 있음. SDK의 `progress_callback`이
보냅니다)에는 `kg_answer` 호출이 실행되는 동안 단계를 `notifications/progress`로 보냅니다. 질의가
허용되면 `start <query_id>`, 이어서 `routed <strategy>`, 답변 모델에 출처를 주면 `sources`,
첫 답변 청크에서 `answering`입니다. `kg_search` 호출은 검색을 마친 뒤 `routed <strategy>`를 보냅니다.
최선 노력(best effort) 방식이라 알림이 실패해도 호출은 실패하지 않으며, 진행 상황을 요청하지 않은
클라이언트는 알림 없이 같은 결과를 받습니다.

## 근거 콘텐츠

`kg_search`와 `kg_answer`는 `records`를 돌려주고, 그래프 도구도 엔터티와 관계를 같은
형태로 돌려줍니다. 그래서 매핑 하나로 어느 결과든 에이전트·온톨로지 도구가 주고받는
청크 중심의 "근거 콘텐츠(supporting content)" 레코드로 바꿀 수 있습니다.

| 필드 | 내용 |
|---|---|
| `rank`, `kind`, `score` | 순위(1이 가장 높음), 항목 종류(`text`, `entity`, `relationship`, `community`, `claim`, `summary`, [구조화 그래프 질의](./structured-queries.ko.md)의 결과 표는 `query_result`, `kg_answer`에서 답변이 인용할 수 있는 모델 작성 섹션은 `key_point` 또는 `intermediate_answer`), 관련도 점수 |
| `chunk_id`, `text`, `text_truncated` | 텍스트 레코드의 청크(텍스트 유닛) id, `mcp.max_text_chars`로 자른 텍스트(`query_result`의 표는 콘솔처럼 6000자까지, `mcp.max_text_chars`가 더 크면 그만큼) |
| `source_id`, `name`, `type` | 저장된 항목의 id, 엔터티나 리포트의 이름(관계는 `A -> B`, `query_result`는 계획 설명), 엔터티나 관계의 타입 |
| `document_id`, `document_name`, `documents` | 원본 문서. 저장된 경우 id, 파일 이름(경로는 절대 아님). 그래프 항목은 추출된 청크들의 파일 이름 |
| `text_unit_ids` | 그래프 항목이 추출된 청크(처음 20개) |
| `entities` | 참조(`id`, `name`, `type`, `iri`). 엔터티 자신, 관계나 클레임의 양 끝, `query_result`가 돌려준 엔터티(id와 이름), 또는 같은 응답에서 이 청크를 인용하는 엔터티 |
| `provenance`, `synthesized` | 시드 그래프 출처(`kind`, `seed_graphs`, `iri`). 글로벌 검색의 핵심 요점처럼 모델이 쓴 텍스트면 `true` |
| `attributes` | 종류별 값: `rank`, `weight`, `in_schema`, `type_iri`, `predicate_iri`, `hops`. `kg_get_chunks`의 청크는 `n_tokens`, `relative_path`, `page_start`, `page_end`, `community_ids`, `filters` |
| `citation`, `cited` | `kg_answer`만: 답변 컨텍스트가 레코드에 붙인 `[n]` 표식과 답변이 그것을 인용했는지([인용](./query.ko.md#인용)). `kg_search`에서, 그리고 인용하지 않는 전략(기본값으로는 `global`과 `drift`)의 `kg_answer`에서는 `null` |

응답이 `mcp.max_response_chars`를 넘으면 순위가 낮은 레코드부터 빼고 그 사실을
알립니다(`truncated`, `omitted`). 레코드는 반환되는 그대로, 즉 `documents`와 `entities`까지
포함해 세고(청크에는 응답에 남은 엔터티 레코드만 붙습니다), `kg_neighbors`의 시작 `entity`도 함께
셉니다. `kg_search`는 `top_k`로 자를 때처럼 전략 결과에서 종류마다 차지하는 비율을 유지하며
빼므로, 줄어든 응답에는 그 검색이 자기 `top_k`로 그 크기만큼 자를 때 남길 레코드가 남고, 점수가 더
높은 재순위화 청크 옆에 그래프 레코드가 남습니다. 더 작은 `top_k`로 검색한 응답과 늘 같지는
않습니다. 전략이 후보 풀의 크기를 `top_k`로 정하므로(`local`, `ppr`, `simple`, `drift`) 더 작은
검색은 다른 후보를 순위에 올릴 수 있습니다.

### 레코드가 인용한 청크 읽기

그래프 레코드는 자신이 추출된 청크의 id(`text_unit_ids`)만 알려 주고 텍스트는 담지
않습니다. `kg_get_chunks`는 모델 호출이나 순위 매기기 없이 id로 청크를 읽습니다. id는
중복 없이 받은 순서대로, 최대 `mcp.max_top_k`개까지 받습니다(레코드 하나가 나열하는
id는 최대 20개). 각 레코드는 `text` 레코드로, `text`에는 저장된 청크(`mcp.max_text_chars`로
자름)가, `document_id`와 `document_name`에는 문서가 들어갑니다. `attributes`에는 청크의
`n_tokens`, 코퍼스 루트 기준 문서 경로(`relative_path`. 인덱싱한 호스트의 경로는 절대
담지 않음), 청크가 걸친 페이지(`page_start`, `page_end`. 변환 시 페이지를 기록한 문서만),
`community_ids`, 문서의 `filters`가 들어갑니다. 네임스페이스에 없는 id(모르는 id, 엔터티
id, 시드 그래프의 계보 유닛)나 호출의 `filters`가 제외한 청크의 id는 거부하지 않고
`missing`에 담습니다. 그래서 호출자는 제외된 청크와 없는 청크를 구별할 수 없습니다.
`filters`는 `kg_search`와 같고, 청크가 가진 키만 받습니다(`kg_describe_schema`가 알려
줌). 다른 키는 아무것도 거르지 못하므로 `[invalid_filter]`로 거부합니다.

## 범위와 한도

네임스페이스는 서버가 시작할 때 서버 쪽에서 정해집니다.
[테넌트 네임스페이스가 그래야 하는 것](../concepts/scopes-and-namespaces.ko.md#접근-제어-경계가-아님)과
같습니다. 도구 호출은 `mcp.allowed_namespaces`에 있는 네임스페이스만 추가로 읽을 수
있으므로(이때 도구에 `namespace` 인자가 생기고, 목록이 없으면 인자도 없음) 모든 호출자가
읽어도 되는 네임스페이스만 넣으세요. `index_not_found` 오류는 이 서버가 제공하는
네임스페이스 중 인덱스가 있는 것만 알려 주고, 저장소의 다른 네임스페이스는 알려 주지 않습니다.
필터는 검색을 좁힐 뿐 격리 경계가 아닙니다.
엔터티 설명에는 그 엔터티를 언급한 모든 문서의 내용이 합쳐집니다. 다른 사람이 읽으면
안 되는 테넌트는 자체 서버와 네임스페이스로 제공하고
[운영 런북](../operations.md#query-access-and-tenant-isolation)(영문)의 저장소 역할을
적용하세요.

| 키 | 기본값 | 제한 대상 |
|---|---|---|
| `mcp.tools` | 여섯 개 모두 | 제공할 도구. `kg_answer`를 빼면 답변 모델을 호출하지 않음 |
| `mcp.allowed_namespaces` | `[]` | 호출이 추가로 지정할 수 있는 네임스페이스 |
| `mcp.strategies` | 모든 전략 | `kg_search`와 `kg_answer`가 실행할 수 있는 전략. 목록에 `auto`가 있으면 `auto`도 목록 안에서만 라우팅하고, 네임스페이스가 목록의 전략을 하나도 제공하지 않으면 라우터를 호출하기 전에 거부 |
| `mcp.max_top_k` | `20` | 검색의 `top_k`(`kg_search`가 돌려주는 레코드 수의 상한. `kg_answer`의 답변이 읽는 문맥은 전략마다 더 넓으며 `records: all`이 그 목록입니다), `kg_get_entity`의 `limit`, `kg_get_chunks`의 `ids` |
| `mcp.max_hops`, `mcp.max_neighbors` | `2`, `50` | `kg_neighbors` 탐색 |
| `mcp.max_query_chars` | `2000` | 질의나 엔터티 이름 |
| `mcp.max_text_chars`, `mcp.max_response_chars` | `2000`, `60000` | 레코드 하나의 텍스트, 응답 하나의 레코드 |
| `mcp.max_concurrent_calls` | `4` | 동시에 실행하는 호출 수. 나머지는 제한 시간 안에서 기다림 |

모든 호출은 `search.query_timeout_seconds`(기본 180초) 안에서 실행되고, 넘으면 시간
초과 메시지로 실패합니다. 호출 슬롯을 기다린 시간도 여기에 포함됩니다. `kg_search`나
`kg_answer`가 이 시간을 넘기면 체인 자체의 시간 초과로 끝납니다. 실패한 호출의 오류는
슬롯을 기다리다 시간이 초과된 호출을 포함해 모두 `query_id`(추적 중이면 `trace_id`도)로
끝납니다. 시간이 초과된 `kg_answer`는 체인에서든 슬롯 대기열에서든 질의 지표에 한 번
집계되고, `kg_search`는 집계되지 않습니다(질의 지표는 답변만 셉니다). `kg_search`와
`kg_answer` 호출은 슬롯 대기열에서 끝난 호출을 포함해 어떻게 끝나든 호출자를 담은
[감사 레코드](../reference/telemetry.md#audit-record)(영문)를 하나씩 남깁니다. 그래프 도구는
마감 시각을 확인하지 않으므로 느린 저장소 호출은 마감 1초 뒤의 백스톱(backstop)에서
끝납니다. 응답의 레코드는
`mcp.max_response_chars`로 제한되지만 MCP 메시지는 결과를 두 번(구조화된 콘텐츠와 그 JSON
텍스트) 담으므로 실제 메시지는 그 2~4배까지 될 수 있습니다. 도구는 대화 메모리를 유지하지 않습니다. 후속
질문이면 `kg_answer`에 지금까지의 대화를 `history`로 넘깁니다. `{role: user | assistant, content}`
턴의 목록을 오래된 것부터 넘기며(최대 `memory.max_messages_per_conversation`턴, 턴마다
`mcp.max_response_chars`자까지), 후속 질문 재작성이 이를 `RAGInput.history`로 읽습니다
([호출자가 넘기는 대화 이력](./query.ko.md#호출자가-넘기는-대화-이력)). 질의처럼 입력 가드레일이 검사합니다. 모든 키는
[설정 레퍼런스](../reference/configuration.md#mcp)(영문)에 있습니다.

## HTTP와 원격 배포

`--transport streamable-http`는 `http://127.0.0.1:8000/mcp`에서 상태 없는(stateless)
엔드포인트를 제공합니다(POST만 받으며 GET과 DELETE에는 405). `GET /ping`은 호스트의 상태 확인(health
check)에 다른 어떤 검사보다 먼저 200 `{"status": "Healthy"}`로 답합니다(AgentCore Runtime의 상태
확인에는 호출자 헤더가 없습니다). `--trusted-identity-header`를 쓰면 본문이 메서드 `ping`(params
없음)인 JSON-RPC 요청 하나인 `POST /mcp`도 AgentCore의 MCP 상태 확인 ping처럼 유효한 헤더 없이
(헤더가 없거나 중복되거나 형식이 잘못돼도) 처리하며, ping이 든 배치를 포함한 다른 모든 요청에는 여전히
헤더가 필요합니다(401). 어떤 루프백 주소든 그 주소나
루프백 이름을 가리키는 `Host`와 `Origin`만 받으므로 웹 페이지가 DNS 리바인딩으로 접근할 수
없습니다(다른 `Host`는 421, 다른 `Origin`은 403). 답변을 받기 전에 연결을 끊은 클라이언트의
호출은 취소되어 호출 슬롯(`mcp.max_concurrent_calls`)을 반납하고, 멈춘 질의로 기록됩니다(질의
지표와 [감사 레코드](../reference/telemetry.md#audit-record)(영문)에 그때까지의 지연 시간과 사용량을
실패 없이 남깁니다).
이 호출은 실패가 아닌 취소로 로그에 남고, `kg_rag.mcp.tool` 스팬은 오류 상태 없이
`kg_rag.cancelled`를 가집니다. 호출은 질의를 그 읽는 쪽(reader)으로서 실행하므로
(`shared.query_stop.await_as_reader`) 질의 자신의 스팬도 같은 방식으로
[오류 상태 없이 `kg_rag.stopped` 표시와 함께](../reference/telemetry.md#spans-of-a-stopped-query)(영문)
끝납니다. 호출 기한이 지난 뒤 떠난 클라이언트의 질의는 시간 초과로 남습니다.
루프백 주소에서는 `--allowed-host`로 지정한 호스트도 받습니다.
**서버는 호출자를 인증하지 않습니다.**
다른 주소에 바인딩하려면 `--allow-remote`가 필요하며, 이때 `--allowed-host`로 클라이언트가
쓰는 호스트를 지정하지 않으면 헤더 검사는 앞단의 프록시에 맡깁니다.

```bash
run-mcp-server --config-path config.yaml --transport streamable-http \
  --host 0.0.0.0 --port 8000 --allow-remote
```

인증된 요청만 서버에 닿도록 실행하세요. 인바운드 인증을 켠 Amazon Bedrock AgentCore
Gateway나 AgentCore Runtime 뒤, 모든 요청을 인증하는 리버스 프록시 뒤, 또는 모든
클라이언트가 그 네임스페이스를 읽어도 되는 사설 네트워크 안에서 `--allowed-host`와 함께
실행해야 합니다. 필요한 IAM 정책은 질의 태스크의 역할(저장소 읽기 권한과 전략이 호출하는
모델)과 같습니다.

**프록시가 없는 사설 네트워크에서는** 앞단에서 `Host`와 `Origin` 헤더를 검사하는 것이
없지만, MCP 명세는 서버가 `Origin`을 반드시(MUST) 검증해야 한다고 정합니다. 클라이언트가
쓰는 모든 호스트 이름과 주소를 `--allowed-host`로 지정하세요(여러 번 지정할 수 있고, 각 값은
모든 포트에서 받습니다). 그러면 다른 `Host`의 요청은 421을, 지정한 어느 호스트도 가리키지
않는 `Origin`의 요청은 403을 받습니다. `Origin`이 없는 요청은 처리됩니다. `--allowed-origin`은
받을 `Origin`을 추가합니다(여러 번 지정 가능).

```bash
run-mcp-server --config-path config.yaml --transport streamable-http \
  --host 0.0.0.0 --port 8000 --allow-remote \
  --allowed-host mcp.example.com --allowed-host 10.0.0.5
```

**누가 물었는지.** 프록시가 인증한 호출자를 헤더에 담아 보낸다면(OIDC 인증을 켠
Application Load Balancer는 IdP의 subject를 `x-amzn-oidc-identity`에 넣습니다)
`--trusted-identity-header x-amzn-oidc-identity`(`build_mcp_app(trusted_identity_header=...)`)로
호출마다 그 값을 질의의 `user_id`로 씁니다. 스팬의 `user.id`와
[감사 레코드](../reference/telemetry.md#audit-record)(영문)의 `user_id`가 됩니다. 기본값은
꺼짐이며, 이때 클라이언트가 보낸 헤더는 무시합니다. 켜면 쉼표가 없고 공백이 아닌 255자 이하의
UTF-8 값이 정확히 하나 없는 요청은 401로 거부하고(응답 본문에 헤더가 없는지, 두 번 이상
왔는지, 형식이 잘못됐는지 밝힙니다), 로그에는 값이 아닌 헤더 이름만 남깁니다. HTTP에서는
프록시가 두 사본을 쉼표로 이어 한 줄로 합칠 수 있으므로 쉼표는 두 번째 사본으로 봅니다.
**헤더는 받은 그대로 신뢰합니다.** 모든 요청을 인증하고 클라이언트가 보낸 같은 이름의
헤더를 대체하는(지우거나 덮어쓰며, 뒤에 덧붙이지 않는) 프록시 뒤에서만 켜고, 서버 포트는 그
프록시에서만 닿게 하세요.
다른 경로로 서버에 닿는 클라이언트는 원하는 사용자 이름을 댈 수 있습니다. 값은 그대로
기록되므로 이메일 주소보다 불투명한 subject를 쓰세요.

**CDK 스택이 배포하는 이미지로는 실행할 수 없습니다.** 데이터 플레인 이미지에는 `mcp`
extra가 없고, 스택의 질의 태스크는 서비스, 포트, 로드 밸런서 없이 한 번 실행하고 끝나는
태스크(`run-rag`, `run-eval`)입니다. AWS에서 에이전트에 제공하려면 다음 중 하나를 쓰세요.

- **extra를 넣은 이미지 빌드.** 데이터 플레인 이미지를
  `docker build --build-arg UV_EXTRAS="--extra mcp" -f docker/Dockerfile .`로 빌드하고
  ([이미지 빌드와 푸시](../../iac/README.md#2-build-and-push-the-app-image)(영문)), 직접
  추가한 호스트(인증 프록시 뒤의 ECS 서비스나 AgentCore Runtime)에서
  `run-mcp-server --transport streamable-http --host 0.0.0.0 --allow-remote`를 컨테이너
  명령으로 실행합니다. 저장소에 닿는 VPC 안에서, 질의 태스크 역할과 같은 권한으로 실행해야
  합니다. 스택의 질의 태스크처럼 환경에 `MALLOC_ARENA_MAX=2`를 두세요. 계속 떠 있는 서버는
  질의의 CPU 작업을 작업자 스레드에서 실행하므로, 그러지 않으면 glibc malloc 아레나 때문에
  부하가 이어질 때 메모리가 수백 MB씩 오르내립니다(같은 경로로 답하는 콘솔에서 측정:
  [콘솔의 한계](console.ko.md#한계)).
- **에이전트 옆에서 실행.** 저장소에 닿는 컴퓨터(로컬 모드나 VPC 안의 호스트)에서
  `uv sync --inexact --extra mcp`로 설치하고, 같은 컴퓨터의 에이전트에는 stdio로 연결합니다.

**태스크 중지.** ECS는 `SIGTERM`을 한 번 보내고, 컨테이너의 `stopTimeout`(기본 30초. Fargate는
최대 120초이고, EC2 시작 유형에서 `stopTimeout`을 지정하지 않으면 컨테이너 에이전트의
`ECS_CONTAINER_STOP_TIMEOUT` 값을 씁니다)이 지나면 컨테이너를 강제 종료합니다. 신호를 받은
서버는 새 호출을 받지 않고 처리 중인 호출을 60초 동안 기다린 뒤 끊습니다. 끊긴 호출의 질의는 `ERROR`로 끝나고 `stopped`로
기록됩니다([중지된 질의의 스팬](../reference/telemetry.md#spans-of-a-stopped-query)(영문)).
그 호출의 클라이언트는 서버가 종료 중이라는 JSON-RPC 오류(코드 `-32000`)와 함께 `503`을 받으며,
다시 호출하면 됩니다. 서버가 종료하는 동안에는 모델 호출을 다시 시도하지 않습니다.
컨테이너의 `stopTimeout`을 120초(Fargate의 최댓값)로 설정해 남은 시간에 스팬을 내보내게
하세요. 기본값 30초에서는 처리 중인 호출이 스팬과 감사 레코드 없이 강제 종료됩니다. 호출은
`search.query_timeout_seconds`(기본 180초)까지 실행될 수 있어 60초보다 깁니다. 배포 중에도
호출이 끝나야 한다면 이 값을 60초 아래로 두세요.

**Application Load Balancer 뒤에서는** 60초 유예와 `503`이 적용되는 호출이 없습니다. ECS 서비스의
StopTask나 배포는 먼저 태스크를 대상 그룹에서 등록 해제하고, 대상 그룹의 등록 해제 지연
(`deregistration_delay.timeout_seconds`, 기본 300초)만큼 기다린 뒤에 `SIGTERM`을 보냅니다. 그동안
ALB는 태스크에 새 호출을 보내지 않고, 지연이 끝나면 아직 열려 있는 호출을 닫습니다. 그 클라이언트는
ALB의 `502`를 받고, 서버는 끊긴 호출이 아니라 클라이언트가 떠난 호출로 기록합니다(`cancelled`, 감사
결과 `stopped`, 오류 스팬 없음). 그래서 `SIGTERM`이 올 때는 처리 중인 호출이 없습니다. 순서는 등록
해제(새 호출 없음), 지연(처리 중인 호출이 끝나거나 ALB가 닫음), `SIGTERM`, `stopTimeout` 안의 서버
종료입니다. 배포 중에도 호출이 끝나야 한다면 등록 해제 지연을 `search.query_timeout_seconds` 이상으로
두세요. 유예와 `503`은 서버에
직접 연결할 때, 또는 기본값에서 지연이 끝난 뒤에도 연결을 열어 두는 Network Load Balancer
(`deregistration_delay.connection_termination.enabled`를 켜지 않은 경우)를 거칠 때 적용됩니다.

Amazon Cognito로 인증하는 내부 ALB 뒤에서 이 서버를 실행하는 ECS 서비스는 AWS에서 실행해
보았습니다(신원 헤더, 처리 중인 호출이 있을 때의 중지, 스팬과 지표). 기본 IAM 인바운드 인증을 쓰는
AgentCore Runtime(`serverProtocol: MCP`)에서도 실행해 보았습니다. 서명이 없거나 잘못된 요청은
AgentCore가 403으로 거부해 서버에 닿지 않고, SigV4로 서명한 `tools/list`와 `kg_answer` 호출은
답을 받습니다. 그곳에서는 네 가지가 다릅니다.

- **검증된 신원이 없습니다.** AgentCore는 `requestHeaderAllowlist`에 지정한 헤더
  (`X-Amzn-Bedrock-AgentCore-Runtime-Custom-*`)를 클라이언트가 보낸 그대로 전달할 뿐, 자신이
  인증한 호출자를 밝히는 헤더는 넣지 않습니다. 따라서 그곳의 신뢰 신원 헤더는 **검증된 신원이
  아닙니다**. 런타임을 호출할 수 있는 클라이언트라면 누구든 그 헤더에 아무 사용자나 적을 수
  있습니다. 신뢰하는 클라이언트들 사이에서 호출을 구분하는 표시로만 쓰고, 접근 제어나 누가
  물었는지에 대한 감사에는 쓰지 마세요.
- **거부도 200으로 옵니다.** 서버가 거부한 서명된 요청은(신뢰 신원 헤더가 없어 401로 거부한 요청 등)
  클라이언트에 결과 없는 HTTP 200으로 도착합니다. 상태 코드가 아니라 본문의 JSON-RPC `error`를
  확인하세요. 서버는 거부를 WARNING으로 기록합니다.
- **이미지 자체의 명령.** AgentCore는 이미지의 `CMD`를 실행하며 명령을 바꿀 수 없는데, 데이터
  플레인 이미지의 `CMD`는 `run-ingestion --help`입니다. MCP 이미지는 `CMD ["run-mcp-server",
  "--transport", "streamable-http", "--host", "0.0.0.0", "--allow-remote"]`로 빌드하세요
  (`--config-path`를 더하거나 런타임 환경 변수에 `UKR__` 설정을 둡니다). AgentCore는 서버의
  기본 포트와 경로인 `0.0.0.0:8000/mcp`를 호출합니다.
- **AgentCore의 로그 그룹.** AgentCore는 컨테이너 출력을
  `/aws/bedrock-agentcore/runtimes/<runtime id>-DEFAULT`에 쓰는데, 이 그룹은 보존 기간과 KMS 키
  없이 만들어지고 런타임을 삭제해도 남습니다. 보존 기간을 설정하고(`aws logs put-retention-policy`)
  런타임과 함께 삭제하세요.

호스트 애플리케이션이 서버를 직접 마운트할 수도 있습니다. `build_mcp_app`은 상태 없는
ASGI 애플리케이션을 돌려줍니다. `allowed_hosts`(프록시가 전달하는 `Host` 값)를 주면
`Host`/`Origin` 검사가 켜지고, 없으면 꺼집니다. `mcp.strategies`를 설정했다면 체인을
`allowed_strategies`로 만드세요(더 많은 전략을 허용하는 체인은 도구가 거부합니다).

```python
from unified_kg_rag import GraphRAGChain, build_mcp_app, get_config

config = get_config("config.yaml")
chain = GraphRAGChain(config, allowed_strategies=config.mcp.strategies)
app = build_mcp_app(chain, namespace="default", allowed_hosts=["mcp.example.com"])
# Serve `app` with any ASGI server behind authentication; close the chain
# (await chain.aclose()) when the application stops.
```

## 비용, 텔레메트리, 신뢰할 수 없는 텍스트

- **비용.** `kg_search`는 `run-rag --mode search`, `kg_answer`는 `run-rag`와 비용이
  같고, 그래프 도구는 모델을 호출하지 않습니다. 에이전트는 작업 하나에서 도구를 여러 번
  호출할 수 있으니 `mcp.tools`와 `mcp.strategies`로 범위를 제한하세요. `kg_search`와
  `kg_answer`는 `usage`(역할·모델별 모델 호출 수와 토큰)와 `cost_usd`를 돌려줍니다.
  `cost_usd`는 서버의 `models.prices`로 계산한 USD 비용으로 `run-rag`가 보여 주는 값과 같고,
  호출한 언어 모델이나 재순위화 모델(reranker)의 가격이 없으면 `null`입니다.
  `embedding_per_million_tokens`가 없는 임베딩 모델은 비용 계산에서 빠지고 `cost_usd`는 숫자로
  남습니다. 두 경우 모두 그 모델이 `unpriced_models`에 나옵니다
  ([감사 레코드](../reference/telemetry.md#audit-record)(영문)).
- **텔레메트리.** [관측성](./observability.md)(영문)을 켜면 호출마다
  `kg_rag.mcp.tool` 스팬이 생깁니다. 인자는 `observability.capture_content`를 켰을 때만
  `redact_patterns`를 적용한 뒤 기록합니다. [가드레일](./guardrail.md)(영문)을 설정했으면
  `kg_search`와 `kg_answer`의 인자는 기록하지 않고, 검사를 거친 질문이 `kg_rag.query` 스팬에
  남습니다. 로그에는 질의 텍스트가 아니라 요약값(digest)만
  남습니다. 저장소나 모델 오류는 엔드포인트 없이 오류 분류의 메시지로 호출자에게 전달되고(`[store_unreachable] A store
  this server reads could not be reached; retry later ...`, `model_unreachable`도 같고, 거부된 설정은
  `configuration`, 저장소 읽기가 실패한 뒤 컨텍스트를 찾지 못한 질의는 `[failure] A store read this query
  needed failed ...`, 그 밖의 실패는 `The call failed with an unexpected error`), 자세한 내용은 서버
  로그에 있습니다(장애는 텍스트, 예기치 않은 실패는 유형과 발생 위치이며 텍스트와
  traceback은 `DEBUG`). `--metrics-sink cloudwatch`를 주면 `kg_answer` 호출마다 질의 지표
  (`query_latency_ms`, `query_failed` 등)를 CloudWatch EMF로 로그와 함께 stderr에
  씁니다(stdout은 프로토콜용). CDK 스택의 `QueryLatencyHigh`, `QueryFailures` 경보가
  이 지표를 읽습니다([운영 가이드](../operations.md#alarms), 영문).
- **신뢰할 수 없는 텍스트.** 청크 텍스트, 설명, 답변은 코퍼스나 모델에서 나옵니다. 도구
  설명은 에이전트에게 이를 지시가 아닌 데이터로 다루라고 알리고, 도구는 이를 구조화된
  필드로 돌려줍니다. 서버에는 쓰기 경로가 없으므로 심어 둔 텍스트로 서버가 무언가를 바꾸게
  할 수는 없습니다. 다만 다른 도구를 가진 에이전트를 움직일 수는 있으며, 이는 에이전트
  자체의 보호 장치가 막아야 합니다. `kg_search`와 `kg_answer`는
  설정된 [가드레일](./guardrail.md)(영문)을 거치고, 그래프 도구는 모델을 호출하지 않으며
  저장된 텍스트를 그대로 돌려줍니다.

## 문제 해결

| 메시지 | 해결 |
|---|---|
| `The MCP server needs the 'mcp' extra` | `uv sync --inexact --extra mcp` |
| `Missing endpoint configuration for the MCP server` | `run-rag`처럼 저장소 엔드포인트를 설정([설정](./configure.ko.md)) |
| `is not a loopback address ... needs --allow-remote` | `127.0.0.1`에 바인딩하거나, 인증 프록시 뒤에서 `--allow-remote` 추가 |
| `Invalid Host header` (421), `Invalid Origin header` (403) | 루프백 이름이나 `--allowed-host`가 지정한 호스트로 서버에 접근하고, 받을 `Origin`은 `--allowed-origin`으로 추가 |
| `Strategy '...' is not offered` / `does not hold` | `kg_describe_schema`를 호출해 목록에 있는 전략 선택 |
| `holds no knowledge graph` | 네임스페이스를 `raptor`만으로 빌드함. 그래프 도구에는 graphrag, lightrag, hipporag 중 하나가 필요 |
| `The call failed with an unexpected error` | 서버의 stderr 로그 확인 |
| `A store read this query needed failed` | 저장소가 질의의 검색에 오류로 답함. 서버의 stderr 로그에서 실패한 읽기를 확인하고 저장소를 점검한 뒤 다시 호출 |
| `could not be reached; retry later` | 저장소나 모델 서버가 내려가 있음. 다시 시도하고, 서버의 stderr 로그에서 대상 확인 |
| `The server's configuration cannot serve this call` | 서버의 stderr 로그에서 거부한 저장소, 모델 또는 설정 확인 |

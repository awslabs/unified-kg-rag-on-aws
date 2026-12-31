# 검색

> 🇬🇧 English version: [retrieval.md](./retrieval.md)

질의는 네 방법론, GraphRAG(커뮤니티 요약), LightRAG(이중 레벨 키워드), HippoRAG 2(개인화
PageRank), RAPTOR(요약 트리, 선택 사항) 중 하나의 전략이나 `iterative` 래퍼를 고르거나,
`auto`(기본값)가 전략을 고르게 합니다. 모든 전략은 같은 인덱스 위에서 하나의
체인으로 실행됩니다. 질의 처리, 검색, 결과 융합(fusion)과 재순위화(rerank)를 거쳐
컨텍스트 예산 안에서 답변을 만들며, 모든 답변은 답변 모델이 실제로 본 출처를 함께
돌려줍니다. 이 문서는 전략과 답변을 좌우하는 선택을 설명합니다. 질의 실행 방법은
[질의](../guides/query.ko.md)에 있고, 전략별 검색 방식은
[설계 §6](../design/retrieval-graphrag-lightrag.md#6-retrieval-methodologies)(영문)의 그림에 있습니다.

## 검색 전략 선택

GraphRAG 전략은 코퍼스 전체를 *요약하고 주제별로 종합*하는 데 강하고, LightRAG 전략은
더 빠르며 *이중 레벨 키워드* 검색을 중심으로 동작하므로 키워드 중심 조회와 저비용
기준선에 적합합니다. `global`을 뺀 모든 전략이 같은 하이브리드 스코어러(BM25, 벡터, 그래프,
RRF, 재순위화)를 쓰며, `simple`과 `naive`는 그래프를 읽지 않습니다.

각 전략은 자기 방법론의 인덱스 산출물을 읽습니다. 그 방법론이 없는 인덱스 네임스페이스에서는
([방법론 프로필](./overview.ko.md#방법론-프로필)) 모델을 호출하기 전에 거절되고, `auto`는
네임스페이스가 가진 방법론의 전략 중에서만 고릅니다.

**GraphRAG(커뮤니티 요약):**

| 전략 | 사용 시점 | 동작 방식 |
|---|---|---|
| `simple` | 모든 인덱스를 한 번에 조회합니다(측정된 빠른 조회는 `naive`입니다) | 네임스페이스가 가진 인덱스마다 BM25 + kNN으로 `top_k` × `retrieval_multiplier`개를 찾고, 그 합집합을 인덱스별로 정규화한 점수로 융합하고 재순위화해 `top_k`개를 남깁니다. 그래프는 순회하지 않습니다. 주장이 켜져 있으면 주장 인덱스를, RAPTOR를 빌드했으면 요약 트리도 읽습니다. |
| `local` | 특정 엔티티에 관한 질문 | 질의 엔티티 → 그래프 순회로 이웃과 관계를 찾아 벡터·키워드 결과와 결합합니다. 켜져 있으면 주장도 넣습니다. 질의 엔티티는 이름으로 순회를 시작하고, 이름이 같은 엔티티가 없으면 최상위 결과(단어 하나만 겹치는 비슷한 이름은 제외)가 가장 좋은 결과 점수의 `search.local_search.seed_score_ratio`배 이상일 때 시작점이 됩니다([레퍼런스](../reference/configuration.md#searchlocal_search), 영문). 커뮤니티 보고서는 기본값으로 질의 엔티티와 가장 비슷한 것을 넣습니다([membership을 기본값으로 쓰지 않는 이유](./defaults-and-evidence.md#local-report-selection), 영문). 텍스트 단위는 HippoRAG 2의 PageRank로 순서를 정합니다(`search.local_search.text_unit_ranking: ppr`가 기본값이고, `support`는 각 단위를 인용하는 엔티티 수로 정합니다. [근거](./defaults-and-evidence.md#local-ppr-ranking), 영문). |
| `global` | "주요 주제는 무엇인가" 같은 넓은 주제 질문 | 계층 한 단면(`search.global_search.community_depth`, 기본값 2. 리포트가 `max_reports_per_level`(기본 99개)보다 많은 단면은 그보다 얕은 단면 중 한도 안에 드는 가장 깊은 단면으로 대신하고, 그런 단면이 없거나 리포트 키 필터가 있으면 질의와 가장 비슷한 리포트 99개를 고름. MuSiQue-200 근거 저장소에서는 모든 질의가 단면 전체가 아니라 201개 중 99개를 map했고, 이 한도를 비교한 실행은 없음([근거](./evidence-runs.md#departures-from-upstream-with-no-run), 영문))의 커뮤니티 리포트를 fast 모델로 점수 매긴 핵심 내용으로 map하고(리포트 `map_context_tokens`마다 호출 1회), 순위를 매긴 핵심 내용으로 답합니다. 동적 선택은 대신 첫 Leiden 분할의 커뮤니티(깊이 0)부터 내려갑니다. 리포트가 다루는 내용만 봅니다([아래](#global이-보지-못하는-것)). 요약형(sensemaking) 질문에서 포괄성과 다양성으로 이 전략을 이긴 전략은 없었고, `drift`, `mix`, `local`, `tree`는 활용도(empowerment)와 직접성에서 이겼습니다([근거](./defaults-and-evidence.md#sensemaking-strategies), 영문). |
| `drift` | 큰 그림과 구체적 사실이 함께 필요한 여러 부분으로 된 질문 | 가상 답변(HyDE)과 비슷한 리포트로 중간 답변과 후속 질의를 만들고, 후속 질의마다 local search를 실행해 새 후속 질의를 얻는 과정을 `n_depth` 라운드 반복한 뒤 답변 모델이 종합합니다. LLM 호출이 가장 많습니다(약 `primer_folds + k_followups * n_depth`회). 측정한 전략 가운데 요약형 질문에 가장 잘 답했으며, 요약형 질문에서 비용과 중앙값 지연 시간은 `global`의 약 두 배였습니다([근거](./defaults-and-evidence.md#sensemaking-strategies), 영문). 멀티홉 질문에서는 둘 다 약 세 배였습니다(Haiku 5.5로 MuSiQue 질문 40개를 두 번 실행: 비용 2.9~3.0배, 중앙값 지연 시간 3.0~3.5배). |
| `auto` | 일반 용도(기본값) | LLM 라우터(`models.roles.strategy_selection`)가 `search.auto_routable_strategies`(기본 local, mix, global, iterative. 질의마다 LLM 호출이 최대 27번인 drift는 추가했을 때만) 중에서 고르며, 커뮤니티 리포트가 하나도 없는 네임스페이스에서는 `global`과 `drift`를 뺍니다. 질문에 이름이 나오지 않는 엔티티를 거쳐 사실을 이어야 하는 질문은 `iterative`로 보내며, 이때 중앙값 기준으로 더 오래 걸립니다([근거](./defaults-and-evidence.md#iterative-follow-up-rounds), 영문). `auto`가 `iterative`를 고르지 않게 하려면 목록에서 빼면 됩니다. 후보 전략이 읽는 추출을 라우터와 동시에 실행하므로 `auto`는 고른 전략을 직접 실행할 때와 걸리는 시간이 같고, 분기한 전략이 읽지 않는 추출도 과금됩니다(질의마다 default 등급 호출 약 1회, [`search.auto_speculative_extraction`](../reference/configuration.md#search), 영문). |

**LightRAG(이중 레벨 키워드):**

| 전략 | 사용 시점 | 동작 방식 |
|---|---|---|
| `mix` | 일반적인 LightRAG 사용 | 저수준 키워드 → 엔티티 인덱스, 고수준 키워드 → 관계 인덱스, 1홉 연결 관계·끝점 엔티티 확장(Neptune 다중 홉은 `search.lightrag_search.enable_graph_expansion`으로 선택)에 **더해** naive 청크 검색 결과를 섞습니다. |
| `hybrid` | 키워드 중심의 그래프 질문 | naive 청크 결과를 섞지 않는 `mix`입니다. |
| `naive` | 빠른 기준선, 비교 평가 | 청크 검색만 합니다(`search.lightrag_search.chunk_stream_top_k`, 기본 20개). 기본값 `--search-type hybrid`는 BM25를 더하며, `--search-type vector`는 upstream LightRAG의 순수 벡터 기준선과 MS GraphRAG의 `basic` 검색에 가깝습니다. |

**HippoRAG 2(개인화 PageRank):**

| 전략 | 사용 시점 | 동작 방식 |
|---|---|---|
| `ppr` | 사실이 몇 개의 엔티티를 거쳐 이어지는 다중 홉 질문, 커뮤니티 보고서 없이 `hipporag`나 `lightrag`만으로 만든 네임스페이스(방법론 `hipporag`) | 질문의 관계 검색 결과(사실, kNN)와 텍스트 단위 검색 결과(BM25 + 벡터)를 시작점으로, 사실의 엔티티 주변 그래프와 그 엔티티가 인용하는 문단에 개인화 PageRank(Personalized PageRank)를 실행합니다(HippoRAG 2, 감쇠 계수 0.5). 순위를 매긴 문단, 문단 검색 결과, 사실을 다른 전략처럼 융합하고 재순위화합니다. 질의마다 LLM 호출은 답변 1회입니다. 비용과 지연 시간이 적은 선택지입니다. 비용은 `local`의 절반 정도이고 중앙값 지연 시간도 짧으며, MuSiQue 질문 205개(gleaning 끔)에서 답변과 검색 결과는 `local`과 약 7점 안에서 차이가 없었습니다. 가장 긴 연쇄에서는 `mix`보다 약했습니다([근거](./defaults-and-evidence.md#the-ppr-strategy), 영문). `auto`는 기본값으로 이 전략으로 보내지 않으므로 직접 지정하거나 `search.auto_routable_strategies`에 추가합니다. 추가하면 근거를 밝힌 WARNING과 함께 로드됩니다([`search.ppr_search`](../reference/configuration.md#searchppr_search), [설계](../design/retrieval-hipporag-raptor.md#64-hipporag-2-personalized-pagerank-ppr-local-ranking), 영문). `local`은 기본값으로 같은 PageRank로 텍스트 단위 순서를 정합니다(`search.local_search.text_unit_ranking`). |

`[lightrag]` 네임스페이스는 커뮤니티와 리포트를 만들지 않습니다
([방법론 프로필](./overview.ko.md#방법론-프로필)). 그런 네임스페이스에서도 포괄적 답변을 쓴 `mix`는
요약형 질문에서 `global`과 대등했습니다([근거](./defaults-and-evidence.md#sensemaking-strategies), 영문).

### global이 보지 못하는 것

`global`은 커뮤니티 리포트로 답하고, 리포트는 서로 연결된 엔티티가
`graph.community_detection.min_community_size`개(기본 3개) 이상인 묶음에만 생깁니다. 다른 메모와
공유하는 엔티티가 없는 메모는 어느 리포트에도 들지 않을 수 있고, 그러면 `global`은 그 메모가 없는
것처럼 답합니다. 문서가 한 문단 이상이면 거의 일어나지 않지만, 한 문장짜리 메모나 작은 로컬 모델이
추출한 그래프에서는 일어납니다([근거](./defaults-and-evidence.md#text-no-community-report-covers), 영문).

수집은 그런 텍스트를 세어 빌드 기록에 남깁니다. 수집 요약과
[`run-describe`](../guides/inspect.md#what-a-description-holds)(영문)가 그 수를 출력하고, `global`
답변에도 담깁니다(`uncovered_text_units`, `run-rag`에서는 답변 뒤 한 줄). 모든 메모가 중요한 질문은
`mix`로, 또는 기본값인 `text_unit_ranking: ppr`을 쓰는 `local`로 물으세요. 둘 다 모든 텍스트 단위를
검색합니다. 리포트가 하나도 없는 네임스페이스에서는 `auto`가 `global`을 고르지 않으며, `global`을 직접
지정하면 [답변을 거절합니다](../guides/query.ko.md#답변-거절).

`mix`와 `hybrid`는 수집이 만드는 관계 인덱스를 읽습니다. 키워드가 나오지 않는 짧은
질의는 원래 질의를 저수준 키워드로 씁니다(원본 LightRAG처럼
`search.lightrag_search.raw_query_fallback_max_len`자 미만일 때. 더 긴 질의는 엔티티와 관계를
검색하지 않습니다).

두 전략은 찾은 엔티티가 인용하는 원문 청크와, 별도 스트림으로 찾은 관계가 인용하는
청크를 더합니다(각각 최대 `search.lightrag_search.chunk_stream_top_k`개. 결과 융합(fusion)이
두 스트림을 번갈아 섞고, 합친 청크는 재순위화(rerank) 뒤에 이 개수로 자릅니다).
`search.lightrag_search.kg_chunk_pick_method`는 항목마다 어떤 청크를 고를지 정합니다.
`weight`(기본값)는 찾은 항목마다 감소하는 비율로 `related_chunk_number`개씩 배정하고,
`vector`는 upstream LightRAG의 기본값처럼 인용된 청크 중 질의와 가장 잘 맞는 청크를
엔티티 쪽과 관계 쪽에서 한 번씩 검색해 고릅니다. 기본값은 `weight` 그대로이고 MMR의
`search.fusion.diversity_lambda`도 0.5를 유지합니다. 다른 값은 측정에서 유의한 차이가
없었습니다([근거](./defaults-and-evidence.md#lightrag-chunk-picking-and-mmr-diversity), 영문).

**후속 라운드:**

| 전략 | 사용 시점 | 동작 방식 |
|---|---|---|
| `iterative` | 마지막 홉이 질문에 이름이 나오지 않는 엔티티에 관한 다중 홉 질문 | `search.iterative_search.base`(기본 `ppr`, `mix` 또는 `local`)를 실행한 뒤 fast 모델 컨트롤러(`models.roles.query_controller`)가 묶은 컨텍스트를 읽습니다. 컨텍스트로 답할 수 없으면 컨트롤러가 지목한 연결(bridge) 엔티티로 기본 검색을 다시 시작하고 후속 질의로 원문 구절을 검색하는 라운드를 최대 `max_rounds`(2)번 반복합니다. 라운드마다 찾은 후보를 융합·재순위화하고 답변 모델은 한 번만 답합니다. 질의마다 기본 전략보다 fast 모델 호출이 1-3번 많습니다. `mix` 기반으로 실행하면 다중 홉 질문에서 `mix`보다 유의하게 잘 답했고 p95 지연 시간은 두 배 넘게 늘었으며, `ppr` 기반은 `mix` 기반과 비슷하거나 더 잘 답하면서 비용은 30%였고([근거](./defaults-and-evidence.md#a-ppr-base), 영문), `auto`는 다중 홉 질문을 이 전략으로 보내고 요약형(sensemaking)·단일 홉 질문은 다른 전략에 맡겼습니다([근거](./defaults-and-evidence.md#iterative-follow-up-rounds), 영문). `auto`가 다중 홉 질문을 이 전략으로 보낼 수 있으며, 기본값으로 선택되지는 않습니다([설계](../design/retrieval-graphrag-lightrag.md#63-iterative-bridge-follow-up-iterative_searchpy-opt-in), 영문). |

**RAPTOR 요약 트리(선택 사항, `raptor` 방법론):**

| 전략 | 사용 시점 | 동작 방식 |
|---|---|---|
| `tree` | 그래프 추출 없는 저렴한 인덱스(`[raptor]`)나 RAPTOR와의 비교. 멀티홉 질문에서는 `naive`보다 나았지만(`answer_contains` +8점, 1회 반복. 그래프도 있는 네임스페이스에서 그래프 신호와 함께 측정했으며 `[raptor]`만 있는 네임스페이스는 측정하지 않음) 그래프 전략보다 크게 낮았습니다([근거](./defaults-and-evidence.md#raptor-summary-tree), 영문) | `indexing.methodologies`에 `raptor`를 넣어 만든 네임스페이스가 필요합니다. 인덱싱 뒤에 텍스트 유닛을 벡터로 군집화하고 군집마다 요약(`models.roles.summary_tree`)하는 일을 레벨마다 반복하며, 요약은 인덱스 언어로 씁니다. 질의는 텍스트 유닛의 BM25 + kNN 검색, 모든 레벨 요약의 검색(RAPTOR의 collapsed tree), 그리고 네임스페이스에 엔티티 인덱스가 있으면 원 질의로 찾은 엔티티를 인용하는 요약과 구절(모델 호출 없음)을 RRF로 융합합니다. 교차 인코더가 구절과 요약을 함께 재순위화하고, 레벨마다 요약은 최대 `max_nodes_per_level`(3)개만 남기며, 남은 요약마다 자기 계보의 구절 `expand_children`(2)개를 함께 가져와 답변이 원문을 인용하게 합니다. 요약은 계보(`text_unit_ids`, `child_ids`)와 함께 출처로 보고됩니다. 비용은 `naive` 질의에 검색 몇 번과 요약 컨텍스트가 더해지고, 더 느립니다. 명시적으로 고를 때만 실행되며, `auto`는 기본값으로 이 전략으로 분기하지 않습니다(한 말뭉치에서 1회 반복한 결과이고, 그 말뭉치에서는 그래프 전략이 더 크게 이겼습니다. `search.auto_routable_strategies`에 추가하면 이 근거를 밝힌 WARNING과 함께 로드됩니다). 다만 `raptor`만 가진 네임스페이스에서는 `auto`가 이 전략으로 대체합니다([설계](../design/retrieval-hipporag-raptor.md#65-raptor-summary-tree-raptor-tree-opt-in), 영문). |

**구조화 그래프 질의(선택 사항, 측정 전):**

| 전략 | 사용 시점 | 동작 방식 |
|---|---|---|
| `structured` | 타입, 관계, 속성으로 엔티티를 세거나 순위를 매기거나 나열하는 질문, 이름이 주어진 두 엔티티 사이의 경로, 시드 엔티티의 속성 | 계획 작성 호출 1회(`models.roles.graph_query`)가 질문을 그래프의 타입, 관계, 속성에 대한 JSON 계획으로 씁니다(질의 원문은 쓰지 않음). 코드는 그래프 프로필로 계획을 검증하고(거부되면 사유를 보여 주며 1회 재작성), 계획에 나온 이름을 하이브리드 엔티티 검색으로 연결하고, 질의의 네임스페이스로 범위를 한정한 Gremlin이나 SQL로 컴파일해 그 결과를 검사한 뒤 읽기 전용으로 실행합니다. 결과 표, 결과가 가리키는 엔티티와 경로, 그것들이 인용하는 구절(그 구절 안의 하이브리드 구절 검색과 융합)이 답변으로 가고, 답변은 계산된 결과를 그대로 씁니다. 문서 필터나 시드 속성 조건 때문에 코드가 최대 `max_scan_rows`개의 일치 항목을 확인해야 하는 경우가 아니면 개수는 정확합니다(상한을 넘으면 "at least N"). 구조화된 답을 얻지 못하면 `search.structured.fallback_strategy`(`local`)를 실행하고 사유를 기록하며, `mode: augment`는 그래프 질의 옆에서 함께 실행합니다. 그래프가 있는 곳(`graphrag`, `lightrag`, `hipporag`)이면 모든 그래프 저장소에서 제공됩니다. `search.auto_routable_strategies`에 넣기 전까지 `auto`는 이 전략으로 분기하지 않습니다([가이드](../guides/structured-queries.ko.md), [설계](../design/structured-queries.md#66-structured-graph-queries-structured-opt-in), 영문). |

## 하이브리드 점수와 재순위화

`global`(커뮤니티 리포트를 map하며, 텍스트 단위는 `search.global_search.text_unit_slots`를
설정할 때만 융합)을 뺀 모든 전략은 출처별 결과(BM25, 벡터, 그리고 `simple`과 `naive`를 뺀
전략의 그래프)를 RRF(reciprocal rank fusion)로 융합하되(인덱스 하나가 버킷 하나인 `simple`은
인덱스마다 정규화한 점수로 융합) 버킷마다 `search.fusion.fusion_weights`로
가중치를 준 뒤 재순위화하고, MMR 다양성을 적용하고, 유형별 할당량으로 자릅니다. 이 순서이므로
융합 점수로 자르다가 재순위화 모델이 맨 위에 놓을 결과를 잃는 일이 없습니다
([설계 §7](../design/scoring-and-citations.md#7-hybrid-scoring-and-token-management), 영문). 재순위화 결과는
질의마다 보고합니다([재순위화 상태](../guides/query.ko.md#재순위화-상태)).

## 답변 형식

`global`은 기본으로 포괄적(comprehensive) 답변 프롬프트를, 나머지 전략은 간결한 프롬프트를
씁니다. 간결한 프롬프트는 한 문장으로 바로 답한 뒤 근거를 짧게 붙입니다
(`custom_prompts.answer_generation_*`). 포괄적 프롬프트는 MS GraphRAG의 global reduce
프롬프트를 본뜬 것으로, 핵심 내용을 모두 설명하는 여러 문단의 마크다운 답변을
씁니다(`custom_prompts.comprehensive_answer_*`). `search.answer_prompt_style`은 이 기본값
위에 합쳐지므로 한 전략만 지정해도 나머지는 그대로입니다.

```yaml
search:
  answer_prompt_style: {drift: comprehensive}   # global stays comprehensive
  query_timeout_seconds: 300                    # see below
# answer_prompt_style: {global: concise}        # concise global answers
```

포괄적 global 답변은 간결한 답변보다 더 많은 내용을 다루지만 덜 직접적이고, 맞비교
LLM 판정은 긴 답변을 선호합니다. 짧은 답을 원하면 `{global: concise}`를 유지하세요. `drift`의
기본값이 간결한 형식인 이유는 포괄적 답변을 쓰면 지연 시간이 기본
`search.query_timeout_seconds` 180초에 가까워지기 때문입니다. `{drift: comprehensive}`를
쓰면 이 마감 시간을 늘리세요(300초면 여유가 있습니다.
[운영 런북](../operations.md#query-deadlines-and-model-timeouts), 영문). 측정 결과는
[기본값과 근거](./defaults-and-evidence.md#answer-style)(영문)에 있습니다.

`auto`는 분기한 전략의 형식을 따릅니다. `answer_match` 점수는 제목이 아닌 첫 줄을 읽으므로(`evaluation.answer_span`)
포괄적 답변은 품질과 관계없이 정확 일치(exact match) 점수가 낮게 나옵니다.

global search는 순위를 매긴 핵심 내용 뒤에 그 내용이 인용한 리포트를 붙여 답변 모델에
넘깁니다. `search.global_search.evidence_tokens`는 이 리포트 본문의 토큰 수를 제한합니다
(가장 점수가 높은 핵심 내용의 리포트부터 리포트 단위로). 기본값은 4000이며, 제한이 없을
때보다 global 질의 비용이 줄었고 측정된 품질 차이는 없었으며 답변은 출처를
유지합니다([근거](./defaults-and-evidence.md#global-evidence-cap), 영문).
`null`(제한 없음)은 컨텍스트 예산이 허용하는 만큼 넣으며, 단면이 크면 global 질의 입력
토큰의 대부분을 차지합니다. `0`(비용이 더 적음)은 MS GraphRAG의 reduce
단계처럼 핵심 내용만 보내며, 이때 답변은 출처를 보고하지 않습니다(핵심
내용은 모델 출력이기 때문입니다. 다만 각 핵심 내용의 인용은 그 내용이 인용한 리포트의 문서를
밝힙니다). 그래서 `retrieval` 평가기는 global 질의의 순위 지표를 0점
처리하지 않고 건너뜁니다(`no_sources_by_config`).

## 컨텍스트 예산

`search.token_manager.max_context_tokens`(`30000`, upstream LightRAG의 예산)는 답변
프롬프트가 받는 검색 컨텍스트입니다. `models.roles.answer_generation`가 출력 예약분과
함께 받을 수 있는 크기로 줄이며 줄일 때 경고를 남기고, `null`이면 그 모델의 컨텍스트
창에서 도출합니다. 섹션 유형마다 그 일부를 상한으로 받아 점수 순서로 채우고, 한 유형이
쓰지 않은 몫은 후보가 남은 유형에 넘어갑니다([설계 §7](../design/scoring-and-citations.md#7-hybrid-scoring-and-token-management), 영문).
유형별 비율과 `local` 슬롯 할당은
[레퍼런스](../reference/configuration.md#searchtoken_manager)(영문)에 있습니다.

# 로컬에서 시작하기

> 🇬🇧 English version: [local.md](./local.md)

로컬 모드는 AWS 계정 없이 호스트 한 대에서 수집, 질의, 평가를 실행하는 개발·평가용
모드입니다(기본값은 여전히 AWS). 기본 설정에서는 그래프 저장소, 벡터·어휘 저장소,
레지스트리가 모두 SQLite 파일이므로 실행할 서비스는
`http://localhost:11434`의 [Ollama](https://ollama.com) 하나뿐입니다. 이 문서에서는 파일 두
개로 된 예제 코퍼스를 인덱싱하고, GraphRAG 전략과 LightRAG 전략으로 질의한 뒤, LLM 판정 모델 없이 답변을
채점합니다.

로컬 모드는 개발과 평가 전용입니다. 내장 저장소는 호스트 한 대와 인덱스당 문서 약
100,000개를 기준으로 하고, 컨테이너에는 인증도 TLS도 없으며, 작은 로컬 모델은 그래프를
더 약하게 추출합니다. 공급자, AWS 모드와 다른 점, 컨테이너로 띄운 저장소는
[Local mode](../guides/local-mode.md)(영문) 가이드에 있습니다.

## 설치

Python 3.11.5–3.13과 Ollama가 필요합니다. 가상 환경에 PyPI 패키지를 `local` extra(Ollama와
OpenAI 호환 클라이언트, PyTorch 없음)와 함께 설치하고 기본 모델 두 개를 내려받으세요.

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install 'unified-kg-rag-on-aws[local]'
ollama pull qwen2.5:7b-instruct
ollama pull bge-m3
```

그러면 이 페이지의 명령을 활성화한 그 환경에서 쓰인 그대로 실행할 수 있습니다. 다른 방법은
두 가지입니다.

- **uv 프로젝트.** [uv](https://docs.astral.sh/uv/)를 쓴다면 Python 3.12로 프로젝트를
  만들고(`uv init --python 3.12`. `uv add`는 패키지의 Python 상한을 확인하지 않습니다)
  `uv add 'unified-kg-rag-on-aws[local]'`을 실행한 뒤, 이 페이지의 명령 앞에 `uv run`을
  붙이세요.
- **저장소 클론.** [콘솔 열기](#콘솔-열기)의 웹 클라이언트 빌드에는 클론이 필요합니다.
  `git clone https://github.com/awslabs/unified-kg-rag-on-aws.git` 뒤 그 안에서
  `uv sync --no-dev --extra local`을 실행하고, 이 페이지의 명령 앞에 `uv run --no-dev`를
  붙이세요. `--no-dev`는 기여자용 테스트·린트 도구를 빼며, 이 옵션이 없으면 `uv sync`와
  `uv run`이 이 도구를 설치합니다. `uv sync`는 지정하지 않은 extra를 지우므로, extra를 더할
  때는 이 명령에 추가하거나 `--inexact`를 붙이세요([설치](./aws.ko.md#설치)).

**재순위화.** 로컬 프리셋은 크로스 인코더로 재순위화하며, 여기에는 `cross-encoder` extra가
필요합니다(`pip install 'unified-kg-rag-on-aws[local,cross-encoder]'`. uv 프로젝트는 같은
사양으로 `uv add`, 클론은 `uv sync --no-dev --extra local --extra cross-encoder`). 없으면
질의는 융합 순서를 그대로 씁니다(INFO 로그를 한 번만 남기며, 각 결과의 `metadata.rerank.status`는
`unavailable`입니다. 설정이나 플래그로 지정한 재순위화 모델이면 경고합니다). Intel Mac(macOS x86_64)에서는
transformers 5.25.0이 이미 PyPI의 최신 PyTorch(2.2.2)를 끄기 때문에 이 extra가 아무것도 설치하지 않고,
새 환경에서는 질의가 융합 순서를 씁니다. Apple Silicon Mac에서는 macOS 14 이상이 필요합니다. Linux에서는 glibc 2.28 이상이
필요하고 CUDA 빌드의 PyTorch(수 GB)를 설치합니다. CPU 빌드를 쓰려면 `pip`에서는
`pip install torch --index-url https://download.pytorch.org/whl/cpu`로 먼저 설치한 뒤 extra를
설치하고, 클론에서는 `uv sync --no-dev --extra local` 뒤에
`uv pip install --torch-backend cpu -e '.[local,cross-encoder]'`을 실행하세요(나중에 그냥
`uv sync`를 실행하면 지워짐).

## 예제 코퍼스 수집

짧은 텍스트 파일 두 개를 만듭니다(이름, 회사, 수치는 모두 지어낸 것입니다).

```bash
mkdir -p sample-corpus
cat > sample-corpus/acme.txt <<'EOF'
Acme Robotics is a manufacturer of warehouse robots based in Springfield.
Alice Chen is the chief engineer at Acme Robotics and leads its motion-control team.
In 2024 Acme Robotics signed a supply agreement with Globex Sensors.
EOF
cat > sample-corpus/globex.txt <<'EOF'
Globex Sensors makes lidar sensors for mobile robots.
Bob Martin runs the sensor division of Globex Sensors.
Under its agreement with Acme Robotics, Globex Sensors supplies the lidar units
for the Acme warehouse robots.
EOF
```

인덱싱합니다.

```bash
run-ingestion --backend local --source-directory ./sample-corpus
```

- **파일.** 설정 파일이 없으면 저장소가 작업 디렉터리의 `.unified-kg-rag/`에
  생기므로(`graph.sqlite3`, `vector.sqlite3`과 레지스트리의 `doc-status.sqlite3`),
  모든 명령을 같은 디렉터리에서 실행하거나 `backend: local`을 적은 설정 파일을
  쓰세요(상대 경로는 그 파일이 있는 디렉터리 기준으로 해석함). `run-ingestion`은
  `./cache/`(`--cache-directory`)에도 실행마다 단계 캐시와 `visualization_data.json`(실행이
  출력하는 경로)을 씁니다. 처음부터 다시 하려면 `.unified-kg-rag/` 디렉터리를 지우거나(공간을
  비우려면 `./cache/`도) `indexing.reset: true`로 한 번 실행합니다.
- **증분 인덱싱**은 프리셋에서 켜져 있습니다(SQLite 문서 상태 레지스트리, 실행 로그에
  절대 경로가 남음). 같은 폴더를 다시 실행하면 새 문서, 변경된 문서, 실패한 문서만
  처리합니다. `providers.doc_status.enabled: false`로 끌 수 있습니다. 레지스트리를 끈
  실행이 만든 저장소에는 레지스트리가 모르는 문서가 들어 있으므로, 레지스트리를 켠 첫
  실행은 종료 코드 2("was built by a run with the doc-status registry off")로 멈춥니다. 이 실행만
  `indexing.reset: true`로(예: `UKR__INDEXING__RESET=true`) 한 번 돌리면 저장소를 다시
  만들고 레지스트리를 채우며, 그다음 실행부터 증분으로 처리합니다.

## GraphRAG와 LightRAG로 질의

`local`은 특정 엔티티와 그 관계를 묻는 질문에 쓰는 GraphRAG 전략이고, `mix`는 LightRAG의
범용 전략입니다.

```bash
run-rag --backend local --search-strategy local --verbose --query "Who is the chief engineer at Acme Robotics?"
run-rag --backend local --search-strategy mix --verbose --query "How are Acme Robotics and Globex Sensors related?"
```

`--verbose`는 답변 뒤에 질의에서 추출한 엔티티, 답변에 쓴 근거 전체(답변이 인용하는 `[n]`, 컨텍스트에
보이지 않은 근거는 `-`, 이어서 순위, 유형인 `entity`, `relationship`, `text`와 이름 또는 파일, 점수,
발췌)와 검색 지표를 출력합니다. 명령은 모든 단계를
`INFO`로 stderr에 기록합니다(stdout에는 결과만 있습니다. `> answer.txt`에는 답변, 인용, 근거
한 줄이 줄바꿈 없는 일반 텍스트로 남고, stdout이 터미널이 아니면 배너, 설정, 진행 상황은
stderr로 갑니다). 결과 옆에 경고만 보려면 명령 앞에 `UKR__LOGGING__LEVEL=WARNING`을 붙이거나
`--log-level WARNING`을 주세요.

`cross-encoder` extra가 있으면 첫 질의는 기본 재순위화 모델인 크로스 인코더
`cross-encoder/mmarco-mMiniLMv2-L12-H384-v1`을 `providers.rerank.revision`이
가리키는 커밋으로 Hugging Face에서 내려받으므로 한 번은 인터넷 연결이 필요하고
시간이 더 걸립니다. 이후 질의는 캐시된 모델을 씁니다. 오프라인 환경에서는 그 커밋을
미리 내려받거나 `providers.rerank.kind: none`으로 설정하세요([Local mode](../guides/local-mode.md), 영문).

`--search-strategy`를 생략하면 LLM 라우터가 질의마다 전략을 고릅니다(`auto`). 어떤
전략을 언제 쓰는지는 [검색 전략 선택](../concepts/retrieval.ko.md#검색-전략-선택)에 있습니다.

## LLM 판정 모델 없이 평가

작은 데이터셋을 만듭니다. `answer`는 `answer_match`가, `reference_sources`는
`retrieval`이, `expected_entities`는 `graph_aware`가 씁니다
([평가 데이터 형식](../guides/evaluate.ko.md#평가-데이터-형식)).

```bash
cat > sample-eval.json <<'EOF'
[
  {
    "id": "q1",
    "question": "Who is the chief engineer at Acme Robotics?",
    "answer": "Alice Chen",
    "reference_sources": ["acme.txt"],
    "expected_entities": ["Alice Chen", "Acme Robotics"]
  },
  {
    "id": "q2",
    "question": "Which company supplies the lidar units for the Acme warehouse robots?",
    "answer": "Globex Sensors",
    "reference_sources": ["globex.txt"],
    "expected_entities": ["Globex Sensors", "Acme Robotics"]
  }
]
EOF
```

기본으로 켜진 평가기 세 개는 LLM 판정 모델이 필요 없습니다. 같은 질문으로 두 전략을
비교합니다.

```bash
run-eval --backend local --data-path sample-eval.json --search-strategy local,mix
```

전략마다 결과, 보고서, 요약 파일과 `evaluation_comparison_<timestamp>.json`(`mix`의 지표를
`local`과 짝지어 비교)이 `outputs/evaluation/run_<timestamp>_<id>/`에 생깁니다. 지표의 뜻은
[평가기](../guides/evaluate.ko.md#평가기)와 [전략 비교](../guides/evaluate.ko.md#전략-비교)에 있습니다.
질문 두 개로는 동작만 확인할 수 있으므로, 차이를 믿으려면 질문 수백 개로 측정하세요.

## 콘솔 열기

웹 콘솔은 같은 로컬 저장소에서 질문, 수집, 평가, 그래프 보기를 합니다. `console` extra가
필요하고, 릴리스 휠에는 빌드된 웹 클라이언트가 들어 있으며, 위 명령처럼 `--backend local`이면
설정 파일 없이 동작합니다.

```sh
pip install 'unified-kg-rag-on-aws[local,console]'
run-console --backend local --source-directory .
```

출력된 주소를 여세요. 각 페이지는 [콘솔](../guides/console.ko.md)에 있습니다. 저장소에서는
웹 클라이언트를 Node.js 20.19 이상으로 한 번 빌드하고 클론의 `uv run --no-dev`를 그대로
붙입니다.

```sh
uv sync --no-dev --inexact --extra console
(cd console/web && npm ci && npm run build)
uv run --no-dev run-console --backend local --source-directory .
```

## 다음 단계

- [Local mode](../guides/local-mode.md)(영문): 다른 모델 서버, 컨테이너로 띄운 저장소,
  로컬 저장소와 Bedrock 모델.
- [설정](../guides/configure.ko.md): 설정을 읽는 순서와 대부분의 실행에서 바꾸는 설정.
- [AWS에서 시작하기](./aws.ko.md): 같은 흐름을 Amazon Neptune, Amazon OpenSearch, Amazon
  Bedrock에서 실행.

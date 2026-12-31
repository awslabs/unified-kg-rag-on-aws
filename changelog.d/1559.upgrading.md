An environment that holds an older release of a dependency below gets a newer one with this release, and one that
pins an older one does not resolve: `numpy` 2.0.0, `pydantic` 2.12.0, `pypdf` 7.2.0, `charset-normalizer` 3.5.3,
`graspologic-native` 1.3.0, `lxml` 6.1.0, `aiohttp` 3.14.4, `langsmith` 0.8.18, `python-dotenv` 1.2.2;
`python-multipart` 0.0.31 (`console`), `opentelemetry-*` 1.45.2 (`otel`), `datasets` 5.0.1 (`eval`). Raise your own
pins first, NumPy 1 and pypdf 6 above all (*Fixed*, *Security*).

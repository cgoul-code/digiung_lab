# Tester

Karakteriseringstester for API-et (`server/`, startet via `query_server.py`). De låser hvordan API-et oppfører seg
i dag (statuskoder og svarformer), slik at en refaktorering kan sjekkes mot dem.

## Oppsett

```bash
.venv/bin/pip install -r requirements.txt -r requirements-dev.txt
```

`requirements-dev.txt` (pytest, pytest-asyncio, responses, ruff) skal ikke deployes.
CI (`.github/workflows/main_lab-document-query.yml`) kjører `ruff check .` og
`pytest -q` før deploy.

## Enhetstester (standard, uten nett)

```bash
.venv/bin/python -m pytest -q
```

- Hver test kjører i egne tmp-mapper (`INDEX_STORAGE`, `DATA_DIR`,
  `DOCUMENT_STORE_PATH`, innstillingsfilene). Repoets JSON-filer og `.env` blir
  ikke lest eller endret.
- HTTP mot eksterne nettsteder stubbes med `responses`, og DNS med en falsk
  resolver (`tests/test_net_guard.py`).
- Embeddings og LLM er byttet ut med deterministiske erstatninger
  (`HashEmbedding`, `MockLLM`, `FakeChatLLM` i `conftest.py`). Utgående
  nettverkskall blir stoppet, så en test som glemmer en mock feiler med en gang.
- Små PDF-er lages i minnet (`pdf_fixtures.py`), og testbanken bygges med den
  falske embeddingen.

### Kjente feil: `xfail`

Tester merket `@pytest.mark.xfail(strict=True)` beskriver ønsket oppførsel for
feil fra revisjonen som ikke er rettet. I dag gjelder det bare autentisering
(admin uten innlogging og historikk med forfalsket identitetsheader), som er
utsatt etter eiers beslutning. De feiler i dag.
Når en feil blir rettet, går testen gjennom og pytest melder `XPASS` som feil.
Fjern da `xfail`-merket.

List dem med begrunnelse, eller kjør dem som vanlige tester for å se feilmeldingene:

```bash
.venv/bin/python -m pytest -q -rx
.venv/bin/python -m pytest -q --runxfail
```

## Azure-tester (ekte Azure OpenAI)

```bash
.venv/bin/python -m pytest -q -m azure
```

Testene leser `AZURE_OPENAI_*` fra `.env`, bygger en liten bank i en tmp-mappe med
ekte embeddings og kjører én runde mot `/skill/query` og én mot `/query`. De koster
litt tokens, skriver ingenting til Azure og hoppes over når `.env` mangler.

## Lint

```bash
.venv/bin/ruff check .
```

Regelsettet i `ruff.toml` er bevisst smalt: syntaksfeil, udefinerte navn, ubrukte
importer og variabler, og muterbare standardargumenter. Ruff brukes ikke til
formatering.

## Ende-til-ende mot en kjørende server

`test/e2e_dokumentbank.py` går gjennom hele livsløpet til en bank mot en server
som kjører. Uten `--server` går skriptet mot `http://localhost:80`. Skal du kjøre
mot en deployet server, må du oppgi adressen selv. Skriptet bruker ekte tokens.

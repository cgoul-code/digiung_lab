"""The language models: LlamaIndex's global Settings and the LangChain chat
models.

Nothing is configured at import. `configure_llama_index()` sets the LlamaIndex
embedding model, LLM and splitter (create_app calls it; the ingest CLI calls
it with llm=False). The chat models are made on first use by LLMProvider,
which the app state holds, so a test can hand it fakes instead.
"""
import os
import re
import threading
from typing import Optional

from langchain_openai import AzureChatOpenAI
from llama_index.core import Settings
from llama_index.core.node_parser import SentenceSplitter
from llama_index.embeddings.azure_openai import AzureOpenAIEmbedding
from llama_index.llms.azure_openai import AzureOpenAI

# Deployments that only accept the default temperature and answer 400 to
# temperature=0.0 (the GPT-6 series and the o-series). Matched on the
# deployment name; override with AZURE_OPENAI_NO_TEMPERATURE_PATTERN.
NO_TEMPERATURE = re.compile(os.getenv("AZURE_OPENAI_NO_TEMPERATURE_PATTERN", r"^(gpt-6|o\d)"), re.I)


def azure_embedding() -> AzureOpenAIEmbedding:
    return AzureOpenAIEmbedding(
        model=os.getenv("AZURE_OPENAI_EMBEDDINGS_MODEL"),
        deployment_name=os.getenv("AZURE_OPENAI_EMBEDDINGS_DEPLOYMENT"),
        api_key=os.getenv("AZURE_OPENAI_EMBEDDINGS_API_KEY"),
        azure_endpoint=os.getenv("AZURE_OPENAI_EMBEDDINGS_ENDPOINT"),
        api_version=os.getenv("AZURE_OPENAI_EMBEDDINGS_API_VERSION"),
    )


def configure_llama_index(*, llm: bool = True) -> None:
    """Set LlamaIndex's global embedding model, LLM (used by /query to write
    the answer) and text splitter from the environment."""
    Settings.embed_model = azure_embedding()
    if llm:
        Settings.llm = AzureOpenAI(
            model=os.getenv("AZURE_OPENAI_DEPLOYMENT_NAME"),
            deployment_name=os.getenv("AZURE_OPENAI_DEPLOYMENT_NAME"),
            api_key=os.getenv("AZURE_OPENAI_API_KEY"),
            azure_endpoint=os.getenv("AZURE_OPENAI_ENDPOINT"),
            api_version=os.getenv("AZURE_OPENAI_API_VERSION"),
            temperature=0.0,
        )
    Settings.text_splitter = SentenceSplitter(chunk_size=1024, chunk_overlap=128)


def chat_llm(deployment: Optional[str]) -> AzureChatOpenAI:
    kwargs = {} if NO_TEMPERATURE.search(deployment or "") else {"temperature": 0.0}
    return AzureChatOpenAI(
        azure_deployment=deployment,
        api_version=os.getenv("AZURE_OPENAI_API_VERSION"),
        api_key=os.getenv("AZURE_OPENAI_API_KEY"),
        azure_endpoint=os.getenv("AZURE_OPENAI_ENDPOINT"),
        timeout=120,
        **kwargs,
    )


class LLMProvider:
    """The two chat models. create_app() builds them up front (ensure()), so a
    bad deployment setting stops the server at startup; models passed in (tests)
    are kept as they are.

    extract:   the strong model, for skills, per-document extraction, metadata
               derivation and template suggestions.
    aggregate: the model for the final cross-document aggregation.
    """

    def __init__(self, extract=None, aggregate=None):
        self._extract = extract
        self._aggregate = aggregate
        self._lock = threading.Lock()

    def ensure(self) -> None:
        """Build any model not passed in, so configuration errors raise now."""
        self.extract
        self.aggregate

    @property
    def extract(self):
        if self._extract is None:
            with self._lock:
                if self._extract is None:
                    self._extract = chat_llm(os.getenv("AZURE_OPENAI_EXTRACT_DEPLOYMENT"))
        return self._extract

    @extract.setter
    def extract(self, model) -> None:
        self._extract = model

    @property
    def aggregate(self):
        if self._aggregate is None:
            with self._lock:
                if self._aggregate is None:
                    self._aggregate = chat_llm(os.getenv("AZURE_OPENAI_AGGREGATE_DEPLOYMENT"))
        return self._aggregate

    @aggregate.setter
    def aggregate(self, model) -> None:
        self._aggregate = model

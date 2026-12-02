"""根据 ``MEDDOX_LLM_BACKEND`` / CLI ``--llm-backend`` 构造 OpenAI 兼容客户端。

``azure``：按模型族在多区域 Azure OpenAI 终结点间加权路由（见 :mod:`meddox.azure_endpoints`）。
Judge 若需走 Anthropic（OpenAI 兼容代理），另设 ``ANTHROPIC_BASE_URL`` / ``ANTHROPIC_AUTH_TOKEN``。
"""

from __future__ import annotations

import os
from typing import Any, Dict, Optional, Tuple

from openai import AsyncAzureOpenAI, AsyncOpenAI, AzureOpenAI, OpenAI

from meddox.azure_endpoints import select_endpoint


class _AsyncAzureChatCompletions:
    def __init__(self, router: "AsyncAzureOpenAIRouter") -> None:
        self._router = router

    async def create(self, *args: Any, **kwargs: Any) -> Any:
        return await self._router._chat_completions_create(*args, **kwargs)


class _AsyncAzureChat:
    def __init__(self, router: "AsyncAzureOpenAIRouter") -> None:
        self.completions = _AsyncAzureChatCompletions(router)


class AsyncAzureOpenAIRouter:
    """与 ``AsyncOpenAI`` 相同仅使用 ``.chat.completions.create``；按请求中的 ``model`` 解析 Azure 部署与终结点。"""

    def __init__(
        self,
        *,
        tenant_id: str,
        api_version: str,
        max_retries: int = 5,
    ) -> None:
        self._tenant_id = tenant_id
        self._api_version = api_version
        self._max_retries = max(0, int(max_retries))
        self._token_provider: Any = None
        self._clients: Dict[str, AsyncAzureOpenAI] = {}
        self.chat = _AsyncAzureChat(self)

    def _ensure_token_provider(self) -> None:
        if self._token_provider is None:
            try:
                from azure.identity import AzureCliCredential, get_bearer_token_provider
            except ImportError as e:
                raise RuntimeError(
                    "Azure 模式需要安装 azure-identity：uv pip install 'azure-identity>=1.0'"
                ) from e
            self._token_provider = get_bearer_token_provider(
                AzureCliCredential(tenant_id=self._tenant_id),
                "https://cognitiveservices.azure.com/.default",
            )

    def _async_client_for(self, azure_endpoint: str) -> AsyncAzureOpenAI:
        self._ensure_token_provider()
        base = str(azure_endpoint).rstrip("/")
        if base not in self._clients:
            self._clients[base] = AsyncAzureOpenAI(
                azure_endpoint=base,
                azure_ad_token_provider=self._token_provider,
                api_version=self._api_version,
                max_retries=self._max_retries,
            )
        return self._clients[base]

    async def _chat_completions_create(self, *args: Any, **kwargs: Any) -> Any:
        logical = kwargs.get("model")
        if logical is None:
            raise TypeError("Azure 路由调用必须传入 model= 模型族名（与路由表键一致）")
        chosen = select_endpoint(str(logical))
        if not chosen:
            raise RuntimeError(
                "Azure routing is not configured. Set MEDDOX_AZURE_ENDPOINTS_JSON "
                "(no endpoint table is bundled)."
            )
        deployment = str(chosen["model"])
        endpoint = str(chosen["endpoints"])
        client = self._async_client_for(endpoint)
        kw = dict(kwargs)
        kw["model"] = deployment
        return await client.chat.completions.create(*args, **kw)


class _SyncAzureChatCompletions:
    def __init__(self, router: "SyncAzureOpenAIRouter") -> None:
        self._router = router

    def create(self, *args: Any, **kwargs: Any) -> Any:
        return self._router._chat_completions_create(*args, **kwargs)


class _SyncAzureChat:
    def __init__(self, router: "SyncAzureOpenAIRouter") -> None:
        self.completions = _SyncAzureChatCompletions(router)


class SyncAzureOpenAIRouter:
    """同步版：供 :class:`meddox.doc_preprocess.med_doc_agent.MedDocAgent` 使用。"""

    def __init__(
        self,
        *,
        tenant_id: str,
        api_version: str,
        max_retries: int = 5,
    ) -> None:
        self._tenant_id = tenant_id
        self._api_version = api_version
        self._max_retries = max(0, int(max_retries))
        self._token_provider: Any = None
        self._clients: Dict[str, AzureOpenAI] = {}
        self.chat = _SyncAzureChat(self)

    def _ensure_token_provider(self) -> None:
        if self._token_provider is None:
            try:
                from azure.identity import AzureCliCredential, get_bearer_token_provider
            except ImportError as e:
                raise RuntimeError(
                    "Azure 模式需要安装 azure-identity：uv pip install 'azure-identity>=1.0'"
                ) from e
            self._token_provider = get_bearer_token_provider(
                AzureCliCredential(tenant_id=self._tenant_id),
                "https://cognitiveservices.azure.com/.default",
            )

    def _sync_client_for(self, azure_endpoint: str) -> AzureOpenAI:
        self._ensure_token_provider()
        base = str(azure_endpoint).rstrip("/")
        if base not in self._clients:
            self._clients[base] = AzureOpenAI(
                azure_endpoint=base,
                azure_ad_token_provider=self._token_provider,
                api_version=self._api_version,
                max_retries=self._max_retries,
            )
        return self._clients[base]

    def _chat_completions_create(self, *args: Any, **kwargs: Any) -> Any:
        logical = kwargs.get("model")
        if logical is None:
            raise TypeError("Azure 路由调用必须传入 model= 模型族名（与路由表键一致）")
        chosen = select_endpoint(str(logical))
        if not chosen:
            raise RuntimeError(
                "Azure routing is not configured. Set MEDDOX_AZURE_ENDPOINTS_JSON "
                "(no endpoint table is bundled)."
            )
        deployment = str(chosen["model"])
        endpoint = str(chosen["endpoints"])
        client = self._sync_client_for(endpoint)
        kw = dict(kwargs)
        kw["model"] = deployment
        return client.chat.completions.create(*args, **kw)


def _azure_tenant(api_version_arg: Optional[str], tenant_arg: Optional[str]) -> Tuple[str, str, int]:
    tenant = (tenant_arg or os.environ.get("MEDDOX_AZURE_TENANT_ID") or "").strip()
    if not tenant:
        raise RuntimeError("Azure backend requires --azure-tenant-id or MEDDOX_AZURE_TENANT_ID (no default tenant is shipped).")
    ver = (
        api_version_arg
        or os.environ.get("MEDDOX_AZURE_OPENAI_API_VERSION")
        or "2025-03-01-preview"
    ).strip()
    retries = int(os.environ.get("MEDDOX_AZURE_MAX_RETRIES", "5") or "5")
    return tenant, ver, retries


def build_sync_llm_client(
    *,
    backend: str,
    azure_tenant_id: Optional[str] = None,
    azure_api_version: Optional[str] = None,
) -> OpenAI | SyncAzureOpenAIRouter:
    backend = (backend or "openai").strip().lower()
    if backend == "openai":
        from meddox.config import API_KEY_GPT, BASE_URL_GPT

        key = API_KEY_GPT
        if not key:
            raise RuntimeError("openai 后端需要 OPENAI_API_KEY（或 MedDocAgent 传入 api_key）")
        return OpenAI(api_key=key, base_url=BASE_URL_GPT)

    if backend == "azure":
        t, ver, retries = _azure_tenant(azure_api_version, azure_tenant_id)
        return SyncAzureOpenAIRouter(tenant_id=t, api_version=ver, max_retries=retries)

    raise ValueError(f"未知 llm backend: {backend}")


def build_async_llm_clients(
    *,
    backend: str,
    azure_tenant_id: Optional[str] = None,
    azure_api_version: Optional[str] = None,
) -> Tuple[Any, Any]:
    """返回 (主链路异步客户端, Judge 异步客户端)。二者可能为同一对象。"""
    backend = (backend or "openai").strip().lower()
    if backend == "openai":
        from meddox.config import API_KEY_GPT, BASE_URL_GPT

        if not API_KEY_GPT:
            raise RuntimeError("openai 后端需要环境变量 OPENAI_API_KEY")
        c = AsyncOpenAI(api_key=API_KEY_GPT, base_url=BASE_URL_GPT)
        return c, _anthropic_judge_client() or c

    if backend == "azure":
        t, ver, retries = _azure_tenant(azure_api_version, azure_tenant_id)
        main: Any = AsyncAzureOpenAIRouter(tenant_id=t, api_version=ver, max_retries=retries)
        return main, _anthropic_judge_client() or main

    raise ValueError(f"未知 llm backend: {backend}")


def _anthropic_judge_client() -> Optional[AsyncOpenAI]:
    """若设置了 ``ANTHROPIC_BASE_URL``（OpenAI 兼容接口），Judge 单独走该网关。"""
    base = (os.environ.get("ANTHROPIC_BASE_URL") or "").strip()
    if not base:
        return None
    token = (os.environ.get("ANTHROPIC_AUTH_TOKEN") or "dummy").strip()
    return AsyncOpenAI(api_key=token, base_url=base.rstrip("/"))

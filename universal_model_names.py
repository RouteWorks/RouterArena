# SPDX-FileCopyrightText: Copyright contributors to the RouterArena project
# SPDX-License-Identifier: Apache-2.0

"""
Universal model names for ICLR router evaluation.

This module contains the list of universal model names that correspond to
files in ./router_evaluation/llm_inference/outputs/
"""

universal_names = [
    # subin0-router: router-side judge (router_usage only) + pool models
    "typesafe/jev-1.14",
    "inclusionai/ling-3.0-flash",
    "deepseek/deepseek-v4-flash@high",
    "google/gemini-3.7-flash@low",
    "z-ai/glm-5.3@low",
    "z-ai/glm-5.3@high",
    "z-ai/glm-5.3-flash@default",
    "deepseek/deepseek-v4.1-flash@low",
    "deepseek/deepseek-v4.1-flash@high",
    "tencent/hy4-flash",
    "google/gemini-3.8-flash@low",
    "google/gemini-3-flash-preview@none",
    "deepseek-ai/DeepSeek-V4-Flash-0731",
    "gpt-5.6-luna",
    "gpt-5.6-terra",
    "ministral-8b-latest",
    "moonshotai/Kimi-K2.6",
    "nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B",
    "gpt-3.5-turbo",
    "gpt-3.5-turbo-1106",
    "gpt-4",
    "gpt-4-turbo",
    "gpt-4.1",
    "gpt-4.1-mini",
    "gpt-4.1-nano",
    "gpt-4o",
    "gpt-4o-mini",
    "gpt-4-1106-preview",
    "o4-mini",
    "gpt-5-chat-latest",
    "gpt-5-mini",
    "gpt-5-nano",
    "gpt-5",
    "gpt-5-chat",
    "gpt-5.2",
    "gpt-5.2-chat",
    "gpt-5.3-chat",
    "gpt-5.4-nano",
    "gpt-5.4",
    "gpt-oss-120b",
    # Anthropic models
    "claude-3-haiku-20240307",
    "claude-3-7-sonnet-20250219",
    "claude-opus-4-1",
    "claude-opus-4-6",
    # Google models
    "gemini-2.0-flash-001",
    "gemini-2.5-flash",
    "gemini-2.5-pro",
    "google/gemini-3.1-flash-lite",
    "google/gemini-2.5-flash-lite",
    "google/gemini-2.5-pro",
    "anthropic/claude-sonnet-4.5",
    "gemini-3-flash-preview",
    # Mistral models
    "mistral-medium",
    "codestral-latest",
    "open-mixtral-8x7b",
    "mistral-large-latest",
    "mistral-medium-latest",
    "mistral-small-latest",
    "open-mistral-7b",
    "open-mistral-nemo",
    # DeepSeek models
    "deepseek-coder",
    "deepseek/deepseek-v4-flash",
    "deepseek-v3.1",
    "deepseek-v3.2",
    # Together AI models
    "meta-llama/Meta-Llama-3.1-70B-Instruct-Turbo",
    "meta-llama/Meta-Llama-3-70B-Instruct-Turbo",
    "meta-llama/Llama-3-70b-chat-hf",
    # OpenRouter
    "mistralai/mixtral-8x7b-instruct",
    "mistralai/mistral-7b-instruct",
    "meta-llama/llama-3-8b-instruct",
    "anthropic/claude-3.5-sonnet",
    "Qwen/QwQ-32B",
    "xiaomi/mimo-v2-flash",
    "mistralai/devstral-2512:free",
    "qwen/qwen3.5-9b",
    "deepseek/deepseek-v3.2",
    "openai/gpt-4o",
    "qwen/qwen3-235b-a22b-2507",
    # Replicate
    "meta/codellama-34b-instruct",
    # AWS Bedrock
    "llama-3-1-8b-instruct",
    "llama-3-2-1b-instruct",
    "llama-3-2-3b-instruct",
    "llama-3-3-70b-instruct",
    "llama-3-1-405b-instruct",
    # Zhipu
    "glm-4-air",
    "glm-4-flash",
    "glm-4-plus",
    # meta models
    "llama-4-maverick-17b-128e-instruct-fp8",
    # xAI models
    "grok-4",
    "grok-4-1-fast-reasoning",
    "grok-4.3",
    # R2-Router
    "qwen/qwen3-235b-a22b-2507",
    "qwen/qwen3-next-80b-a3b-instruct",
    "qwen/qwen3-30b-a3b-instruct-2507",
    "Qwen/Qwen3-Coder-Next",
    "qwen/qwen3-coder-30b-a3b-instruct",
    "mistralai/ministral-3b-2512",
    "mistralai/ministral-3-3b-2512",
    "mistralai/ministral-3-8b-2512",
    "mistralai/ministral-3-14b-2512",
    "google/gemma-3n-e4b-it",
    "claude-haiku-4.5",
    # Weave Router (v0.27)
    "claude-opus-4-7",
    "claude-sonnet-4-5",
    "claude-haiku-4-5",
    "gpt-5.5",
    "gpt-5.4-mini",
    "gemini-3.1-pro-preview",
    "gemini-3.1-flash-lite-preview",
    "deepseek/deepseek-v4-pro",
    "qwen/qwen3.5-flash-02-23",
    "deepseek/deepseek-v4-flash",
    "moonshotai/kimi-k2.5",
    # OrcaRouter pool additions
    "claude-sonnet-4",
    "claude-haiku-4-5-20251001",
    "deepseek-chat",
    "deepseek-reasoner",
    "gemini-2.5-flash-lite",
    "qwen3-235b-a22b-instruct-2507",
    "qwen3-30b-a3b-instruct-2507",
    # Lynkr pool additions (all served via OpenRouter)
    "openai/gpt-oss-120b",
    "z-ai/glm-4.7",
    # Sqwish Router pool additions (OpenRouter-served)
    "gpt-oss-20b",
    "xiaomi/mimo-v2.5",
    # Paix2-router pool additions
    "MiniMax-M3",
    "agnes-2.0-flash",
    "THUDM/GLM-4-9B-0414",
    "deepseek-ai/DeepSeek-R1-0528-Qwen3-8B",
    # KT-ModelRouter pool additions
    "google/gemma-4-31b-it",
    # R2-Router (resubmission) self-hosted pool additions
    "google/gemma-4-26b-a4b-it",
    "nvidia/nemotron-3.5-lightning",
    "ibm-granite/granite-4.2-30b",
    # DT-Router candidate models
    "lingdt-3.0-flash",
    "anthropic/claude-haiku-5.5",
    "glm-5.3-flash",
    "google/gemini-3.8-flash",
    "deepseek/deepseek-v4.1-flash",
    # Divyam router pool additions
    "gemini-3.8-flash",
    # OpenGateway og/auto: router-side decision model (router_usage only)
    "sionic-ai/jev-omni",
    # liner-router: router-side judge model (router_usage only)
    "typesafe/jev-1.13",
    # prakani-router: decision model answering multiple-choice queries (priced in model_profiles.yaml)
    "typesafe/jev-1.14",
    # BizRouter submission pool additions (2026-10-13)
    "anthropic/claude-opus-5.5",
    "anthropic/claude-sonnet-5.5",
    "google/gemini-3.5-flash-lite",
    "google/gemini-3.7-flash",
    # argrouter pool additions (all served via OpenRouter)
    "google/gemini-3.7-flash@low",
    "google/gemini-3.7-flash@minimal",
    "deepseek/deepseek-v4.1-flash-1017",
    "tencent/hy4-flash",
    "google/gemini-3.8-flash",
    "moonshotai/kimi-k3",
    "openai/gpt-5.6-luna",
    "openai/gpt-5.6-sol",
    "openai/gpt-5.6-terra",
    "openai/gpt-6-luna",
    "openai/gpt-6-sol",
    "openai/gpt-6.1-sol",
    "upstage/solar-mini",
    "upstage/solar-pro-2",
    "upstage/solar-pro3",
    "upstage/solar-pro4",
    "z-ai/glm-5.3-flash",
    # liner-router-v2
    "deepseek/deepseek-v4-flash@high",
    "google/gemini-3-flash-preview@minimal",
    "google/gemini-3.8-flash@low",
    # DT-Router
    "inclusionai/ling-3.0-flash",
    "perplexity/pplx-decider-v1.3",
    # BizRouter submission additions (2026-12-16)
    "google/gemini-decision-1",
    "openai/gpt-6.1-terra",
]


mapping: dict[str, str] = {
    # this mapping is for the model names in your config file to be converted to universal model names that is supported in our pipeline.
    # OrcaRouter provider-prefixed → bare forms (used by arena-eval pipeline)
    "anthropic/claude-sonnet-4": "claude-sonnet-4",
    "anthropic/claude-sonnet-4-5": "claude-sonnet-4-5",
    "anthropic/claude-haiku-4-5-20251001": "claude-haiku-4-5-20251001",
    "deepseek/deepseek-chat": "deepseek-chat",
    "deepseek/deepseek-reasoner": "deepseek-reasoner",
    "google/gemini-2.5-flash": "gemini-2.5-flash",
    "google/gemini-2.5-flash-lite": "gemini-2.5-flash-lite",
    "openai/gpt-4o-mini": "gpt-4o-mini",
    "openai/gpt-5-mini": "gpt-5-mini",
    "alibaba/qwen3-235b-a22b-instruct-2507": "qwen3-235b-a22b-instruct-2507",
    "alibaba/qwen3-30b-a3b-instruct-2507": "qwen3-30b-a3b-instruct-2507",
    # KT-ModelRouter: provider-prefixed form used in our predictions file
    "google/gemini-3-flash-preview": "gemini-3-flash-preview",
}


class ModelNameManager:
    """
    Manager for model names.
    """

    def __init__(self):
        self.universal_names = universal_names
        # Basic mapping for common variations

        self.missing_models = set()

    def get_universal_name_non_static(self, model_name: str) -> str:
        """Convert a model name to its universal equivalent."""

        if model_name in universal_names:
            return model_name
        elif model_name in mapping:
            return mapping[model_name]
        else:
            self.missing_models.add(model_name)
            # raise ValueError(f"Model name {model_name} not found in universal_names or mapping")

        return model_name

    @staticmethod
    def get_universal_name(model_name: str) -> str:
        """Convert a model name to its universal equivalent."""

        if model_name in universal_names:
            return model_name
        elif model_name in mapping:
            return mapping[model_name]
        else:
            # self.missing_models.add(model_name)
            raise ValueError(
                f"Model name {model_name} not found in universal_names or mapping"
            )

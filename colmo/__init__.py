"""COLMo — Cloud Orchestrated Local Models.

Cost-arbitrage architecture: a cloud supervisor plans and synthesizes while
local model workers do token-heavy processing.
"""

from colmo.config import AppConfig, ModelConfig, ModelProvider, load_app_config
from colmo.harness.adapters.base import (
    GenerationConfig,
    InvocationFailureKind,
    InvocationFailureMetadata,
    Message,
    ModelClient,
    ModelInvocationError,
    ModelResponse,
)
from colmo.harness.model_execution import (
    ModelConfigurationError,
    ModelExecution,
    ModelRole,
    build_model_execution,
)
from colmo.pricing import (
    ModelPricing,
    PricingMethod,
    PricingRegistry,
    load_pricing_registry,
)

__version__ = "0.1.0"

__all__ = [
    "AppConfig",
    "GenerationConfig",
    "InvocationFailureKind",
    "InvocationFailureMetadata",
    "Message",
    "ModelClient",
    "ModelConfig",
    "ModelConfigurationError",
    "ModelExecution",
    "ModelInvocationError",
    "ModelPricing",
    "ModelProvider",
    "ModelResponse",
    "ModelRole",
    "PricingMethod",
    "PricingRegistry",
    "build_model_execution",
    "load_app_config",
    "load_pricing_registry",
]

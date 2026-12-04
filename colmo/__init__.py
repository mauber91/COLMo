"""COLMo — Cloud Orchestrated Local Models.

A harness for orchestrating local small models with a SOTA cloud supervisor:
the cloud plans, verifies, selectively escalates, and synthesizes while local
models handle token-heavy reading and extraction.
"""

from colmo.config import AppConfig, ModelConfig, ModelProvider, load_app_config
from colmo.harness.adapters.anthropic import AnthropicAdapter
from colmo.harness.adapters.base import (
    GenerationConfig,
    InvocationFailureKind,
    InvocationFailureMetadata,
    Message,
    ModelClient,
    ModelInvocationError,
    ModelResponse,
)
from colmo.harness.adapters.demo import DemoLocalWorkerAdapter, DemoSupervisorAdapter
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
from colmo.product import (
    CloudEndpointConfig,
    COLMoHarness,
    ExecutionMode,
    HarnessConfig,
    HarnessRunResult,
    LocalEndpointConfig,
    RunStore,
    demo_harness_config,
    load_harness_config,
    save_harness_config,
)
from colmo.schemas import Document
from colmo.systems.adaptive_colmo import (
    AdaptiveCOLMoResult,
    AdaptiveCOLMoSystem,
    AdaptivePolicy,
    OrchestrationEvent,
    RunEconomics,
    SubtaskOutcome,
)

__version__ = "0.2.0"

__all__ = [
    "AdaptiveCOLMoResult",
    "AdaptiveCOLMoSystem",
    "AdaptivePolicy",
    "AnthropicAdapter",
    "AppConfig",
    "COLMoHarness",
    "CloudEndpointConfig",
    "DemoLocalWorkerAdapter",
    "DemoSupervisorAdapter",
    "Document",
    "ExecutionMode",
    "GenerationConfig",
    "HarnessConfig",
    "HarnessRunResult",
    "InvocationFailureKind",
    "InvocationFailureMetadata",
    "LocalEndpointConfig",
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
    "OrchestrationEvent",
    "PricingMethod",
    "PricingRegistry",
    "RunEconomics",
    "RunStore",
    "SubtaskOutcome",
    "build_model_execution",
    "demo_harness_config",
    "load_app_config",
    "load_harness_config",
    "load_pricing_registry",
    "save_harness_config",
]

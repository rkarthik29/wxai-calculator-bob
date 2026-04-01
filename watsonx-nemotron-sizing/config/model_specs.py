"""
Model specifications for NVIDIA Nemotron models.
Contains parameter counts, architecture details, and memory requirements.
"""

NEMOTRON_MODELS = {
    "Nemotron-8B": {
        "parameters": 8_000_000_000,
        "hidden_size": 4096,
        "num_layers": 32,
        "num_attention_heads": 32,
        "vocab_size": 256000,
        "context_length": 32768,
        "description": "8 billion parameter model - suitable for most general tasks"
    },
    "Nemotron-70B": {
        "parameters": 70_000_000_000,
        "hidden_size": 8192,
        "num_layers": 80,
        "num_attention_heads": 64,
        "vocab_size": 256000,
        "context_length": 32768,
        "description": "70 billion parameter model - high performance for complex tasks"
    },
    "Nemotron-340B": {
        "parameters": 340_000_000_000,
        "hidden_size": 18432,
        "num_layers": 96,
        "num_attention_heads": 128,
        "vocab_size": 256000,
        "context_length": 32768,
        "description": "340 billion parameter model - state-of-the-art performance"
    }
}

# Quantization configurations
QUANTIZATION_CONFIGS = {
    "FP32": {
        "bytes_per_param": 4,
        "efficiency_factor": 0.5,
        "description": "Full precision (32-bit floating point)",
        "quality": "Highest quality, largest memory footprint"
    },
    "FP16": {
        "bytes_per_param": 2,
        "efficiency_factor": 0.7,
        "description": "Half precision (16-bit floating point)",
        "quality": "Excellent quality, 50% memory reduction"
    },
    "INT8": {
        "bytes_per_param": 1,
        "efficiency_factor": 0.85,
        "description": "8-bit integer quantization",
        "quality": "Good quality, 75% memory reduction"
    },
    "INT4": {
        "bytes_per_param": 0.5,
        "efficiency_factor": 0.9,
        "description": "4-bit integer quantization",
        "quality": "Acceptable quality, 87.5% memory reduction"
    }
}

# Deployment scenarios with SLA requirements
DEPLOYMENT_SCENARIOS = {
    "Development": {
        "availability_target": 0.95,
        "latency_target_p99": 5000,  # milliseconds
        "redundancy_factor": 1.0,
        "description": "Development and testing environment"
    },
    "Staging": {
        "availability_target": 0.99,
        "latency_target_p99": 2000,
        "redundancy_factor": 1.5,
        "description": "Pre-production staging environment"
    },
    "Production": {
        "availability_target": 0.999,
        "latency_target_p99": 1000,
        "redundancy_factor": 2.0,
        "description": "Production environment with high availability"
    },
    "Production-HA": {
        "availability_target": 0.9999,
        "latency_target_p99": 500,
        "redundancy_factor": 3.0,
        "description": "Production with disaster recovery and multi-region"
    }
}

def get_model_info(model_name: str) -> dict:
    """Get model specifications by name."""
    return NEMOTRON_MODELS.get(model_name, {})

def get_quantization_info(quant_type: str) -> dict:
    """Get quantization configuration by type."""
    return QUANTIZATION_CONFIGS.get(quant_type, {})

def get_deployment_info(scenario: str) -> dict:
    """Get deployment scenario configuration."""
    return DEPLOYMENT_SCENARIOS.get(scenario, {})

def list_available_models() -> list:
    """List all available model names."""
    return list(NEMOTRON_MODELS.keys())

def list_quantization_types() -> list:
    """List all available quantization types."""
    return list(QUANTIZATION_CONFIGS.keys())

def list_deployment_scenarios() -> list:
    """List all available deployment scenarios."""
    return list(DEPLOYMENT_SCENARIOS.keys())

# Made with Bob

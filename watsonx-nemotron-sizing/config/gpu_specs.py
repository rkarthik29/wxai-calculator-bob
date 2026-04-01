"""
GPU specifications and hardware configurations.
Contains VRAM, compute capabilities, and pricing information.
"""

GPU_SPECS = {
    "NVIDIA A100 40GB": {
        "vram_gb": 40,
        "tflops_fp16": 312,
        "tflops_fp32": 156,
        "memory_bandwidth_gbps": 1555,
        "nvlink_bandwidth_gbps": 600,
        "optimal_batch_size": 32,
        "description": "High-performance GPU for AI workloads",
        "generation": "Ampere"
    },
    "NVIDIA A100 80GB": {
        "vram_gb": 80,
        "tflops_fp16": 312,
        "tflops_fp32": 156,
        "memory_bandwidth_gbps": 2039,
        "nvlink_bandwidth_gbps": 600,
        "optimal_batch_size": 64,
        "description": "High-memory variant for large models",
        "generation": "Ampere"
    },
    "NVIDIA H100 80GB": {
        "vram_gb": 80,
        "tflops_fp16": 989,
        "tflops_fp32": 494,
        "memory_bandwidth_gbps": 3350,
        "nvlink_bandwidth_gbps": 900,
        "optimal_batch_size": 64,
        "description": "Latest generation, highest performance",
        "generation": "Hopper"
    },
    "NVIDIA L40S 48GB": {
        "vram_gb": 48,
        "tflops_fp16": 362,
        "tflops_fp32": 181,
        "memory_bandwidth_gbps": 864,
        "nvlink_bandwidth_gbps": 0,
        "optimal_batch_size": 32,
        "description": "Cost-effective option for inference",
        "generation": "Ada Lovelace"
    }
}

# IBM watsonx.ai GPU pricing (USD per hour)
WATSONX_PRICING = {
    "NVIDIA A100 40GB": {
        "pay_as_you_go": 4.50,
        "reserved_1yr": 3.15,
        "reserved_3yr": 2.25,
        "description": "watsonx.ai GPU Small"
    },
    "NVIDIA A100 80GB": {
        "pay_as_you_go": 6.50,
        "reserved_1yr": 4.55,
        "reserved_3yr": 3.25,
        "description": "watsonx.ai GPU Medium"
    },
    "NVIDIA H100 80GB": {
        "pay_as_you_go": 10.00,
        "reserved_1yr": 7.00,
        "reserved_3yr": 5.00,
        "description": "watsonx.ai GPU Large"
    },
    "NVIDIA L40S 48GB": {
        "pay_as_you_go": 3.50,
        "reserved_1yr": 2.45,
        "reserved_3yr": 1.75,
        "description": "watsonx.ai GPU Inference"
    }
}

# AWS pricing (USD per hour) - EC2 P-series and G-series
AWS_PRICING = {
    "NVIDIA A100 40GB": {
        "on_demand": 5.12,
        "reserved_1yr": 3.07,
        "reserved_3yr": 2.05,
        "spot": 1.54,
        "instance_type": "p4d.24xlarge (8 GPUs)",
        "per_gpu": 0.64
    },
    "NVIDIA A100 80GB": {
        "on_demand": 7.20,
        "reserved_1yr": 4.32,
        "reserved_3yr": 2.88,
        "spot": 2.16,
        "instance_type": "p4de.24xlarge (8 GPUs)",
        "per_gpu": 0.90
    },
    "NVIDIA H100 80GB": {
        "on_demand": 12.00,
        "reserved_1yr": 7.20,
        "reserved_3yr": 4.80,
        "spot": 3.60,
        "instance_type": "p5.48xlarge (8 GPUs)",
        "per_gpu": 1.50
    },
    "NVIDIA L40S 48GB": {
        "on_demand": 4.00,
        "reserved_1yr": 2.40,
        "reserved_3yr": 1.60,
        "spot": 1.20,
        "instance_type": "g6.xlarge",
        "per_gpu": 4.00
    }
}

# Azure pricing (USD per hour)
AZURE_PRICING = {
    "NVIDIA A100 40GB": {
        "pay_as_you_go": 5.40,
        "reserved_1yr": 3.51,
        "reserved_3yr": 2.43,
        "spot": 1.62,
        "instance_type": "NC A100 v4"
    },
    "NVIDIA A100 80GB": {
        "pay_as_you_go": 7.56,
        "reserved_1yr": 4.91,
        "reserved_3yr": 3.40,
        "spot": 2.27,
        "instance_type": "NC A100 v4"
    },
    "NVIDIA H100 80GB": {
        "pay_as_you_go": 11.88,
        "reserved_1yr": 7.72,
        "reserved_3yr": 5.35,
        "spot": 3.56,
        "instance_type": "ND H100 v5"
    },
    "NVIDIA L40S 48GB": {
        "pay_as_you_go": 4.20,
        "reserved_1yr": 2.73,
        "reserved_3yr": 1.89,
        "spot": 1.26,
        "instance_type": "NC L40S v3"
    }
}

# GCP pricing (USD per hour)
GCP_PRICING = {
    "NVIDIA A100 40GB": {
        "on_demand": 4.89,
        "committed_1yr": 3.42,
        "committed_3yr": 2.44,
        "preemptible": 1.47,
        "instance_type": "a2-highgpu-1g"
    },
    "NVIDIA A100 80GB": {
        "on_demand": 6.85,
        "committed_1yr": 4.80,
        "committed_3yr": 3.43,
        "preemptible": 2.06,
        "instance_type": "a2-ultragpu-1g"
    },
    "NVIDIA H100 80GB": {
        "on_demand": 11.34,
        "committed_1yr": 7.94,
        "committed_3yr": 5.67,
        "preemptible": 3.40,
        "instance_type": "a3-highgpu-8g"
    },
    "NVIDIA L40S 48GB": {
        "on_demand": 3.78,
        "committed_1yr": 2.65,
        "committed_3yr": 1.89,
        "preemptible": 1.13,
        "instance_type": "g2-standard-4"
    }
}

# Storage pricing (USD per GB per month)
STORAGE_PRICING = {
    "watsonx.ai": {
        "block_storage": 0.12,
        "object_storage": 0.023,
        "backup_storage": 0.015
    },
    "AWS": {
        "ebs_gp3": 0.08,
        "s3_standard": 0.023,
        "s3_glacier": 0.004
    },
    "Azure": {
        "managed_disk": 0.10,
        "blob_hot": 0.018,
        "blob_cool": 0.01
    },
    "GCP": {
        "persistent_disk": 0.04,
        "cloud_storage": 0.020,
        "nearline": 0.010
    }
}

# Network egress pricing (USD per GB)
NETWORK_PRICING = {
    "watsonx.ai": 0.09,
    "AWS": 0.09,
    "Azure": 0.087,
    "GCP": 0.12
}

def get_gpu_specs(gpu_name: str) -> dict:
    """Get GPU specifications by name."""
    return GPU_SPECS.get(gpu_name, {})

def get_pricing(provider: str, gpu_name: str, pricing_model: str = "pay_as_you_go") -> float:
    """
    Get GPU pricing for a specific provider and pricing model.
    
    Args:
        provider: Cloud provider name (watsonx.ai, AWS, Azure, GCP)
        gpu_name: GPU model name
        pricing_model: Pricing model (pay_as_you_go, on_demand, reserved_1yr, etc.)
    
    Returns:
        Price per GPU per hour in USD
    """
    pricing_map = {
        "watsonx.ai": WATSONX_PRICING,
        "AWS": AWS_PRICING,
        "Azure": AZURE_PRICING,
        "GCP": GCP_PRICING
    }
    
    provider_pricing = pricing_map.get(provider, {})
    gpu_pricing = provider_pricing.get(gpu_name, {})
    
    # Handle different pricing model names across providers
    if provider == "AWS":
        if pricing_model == "pay_as_you_go":
            pricing_model = "on_demand"
    elif provider == "GCP":
        if pricing_model == "pay_as_you_go":
            pricing_model = "on_demand"
        elif "reserved" in pricing_model:
            pricing_model = pricing_model.replace("reserved", "committed")
    
    return gpu_pricing.get(pricing_model, 0.0)

def list_available_gpus() -> list:
    """List all available GPU names."""
    return list(GPU_SPECS.keys())

def get_storage_pricing(provider: str, storage_type: str = "block_storage") -> float:
    """Get storage pricing per GB per month."""
    return STORAGE_PRICING.get(provider, {}).get(storage_type, 0.0)

def get_network_pricing(provider: str) -> float:
    """Get network egress pricing per GB."""
    return NETWORK_PRICING.get(provider, 0.0)

# Made with Bob

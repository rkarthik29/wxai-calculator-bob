"""
GPU requirements calculator.
Calculates VRAM needs, GPU count, and hardware recommendations.
"""

import math
from typing import Dict, Tuple
from config.model_specs import get_model_info, get_quantization_info
from config.gpu_specs import get_gpu_specs, list_available_gpus


class GPUCalculator:
    """Calculate GPU requirements for model deployment."""
    
    def __init__(self):
        self.safety_buffer = 1.2  # 20% safety buffer for VRAM
        
    def calculate_model_memory(self, model_name: str, quantization: str) -> float:
        """
        Calculate base model memory requirements in GB.
        
        Args:
            model_name: Name of the model
            quantization: Quantization type (FP32, FP16, INT8, INT4)
            
        Returns:
            Memory required in GB
        """
        model_info = get_model_info(model_name)
        quant_info = get_quantization_info(quantization)
        
        if not model_info or not quant_info:
            return 0.0
        
        parameters = model_info["parameters"]
        bytes_per_param = quant_info["bytes_per_param"]
        
        # Convert to GB
        memory_gb = (parameters * bytes_per_param) / (1024 ** 3)
        
        return memory_gb
    
    def calculate_kv_cache_memory(
        self, 
        model_name: str, 
        quantization: str,
        batch_size: int,
        sequence_length: int
    ) -> float:
        """
        Calculate KV cache memory requirements in GB.
        
        Args:
            model_name: Name of the model
            quantization: Quantization type
            batch_size: Batch size for inference
            sequence_length: Maximum sequence length
            
        Returns:
            KV cache memory in GB
        """
        model_info = get_model_info(model_name)
        quant_info = get_quantization_info(quantization)
        
        if not model_info or not quant_info:
            return 0.0
        
        hidden_size = model_info["hidden_size"]
        num_layers = model_info["num_layers"]
        bytes_per_param = quant_info["bytes_per_param"]
        
        # KV cache = batch_size × seq_length × hidden_size × num_layers × 2 (K and V) × bytes
        kv_cache_bytes = (
            batch_size * 
            sequence_length * 
            hidden_size * 
            num_layers * 
            2 *  # Key and Value
            bytes_per_param
        )
        
        # Convert to GB
        kv_cache_gb = kv_cache_bytes / (1024 ** 3)
        
        return kv_cache_gb
    
    def calculate_activation_memory(
        self,
        model_name: str,
        batch_size: int,
        sequence_length: int
    ) -> float:
        """
        Calculate activation memory requirements in GB.
        
        Args:
            model_name: Name of the model
            batch_size: Batch size for inference
            sequence_length: Maximum sequence length
            
        Returns:
            Activation memory in GB
        """
        model_info = get_model_info(model_name)
        
        if not model_info:
            return 0.0
        
        hidden_size = model_info["hidden_size"]
        
        # Rough estimate: batch_size × seq_length × hidden_size × 4 bytes × overhead factor
        overhead_factor = 8  # Account for intermediate activations
        activation_bytes = (
            batch_size * 
            sequence_length * 
            hidden_size * 
            4 *  # FP32 for activations
            overhead_factor
        )
        
        # Convert to GB
        activation_gb = activation_bytes / (1024 ** 3)
        
        return activation_gb
    
    def calculate_total_vram(
        self,
        model_name: str,
        quantization: str,
        batch_size: int,
        sequence_length: int
    ) -> Dict[str, float]:
        """
        Calculate total VRAM requirements with breakdown.
        
        Returns:
            Dictionary with memory breakdown
        """
        model_memory = self.calculate_model_memory(model_name, quantization)
        kv_cache = self.calculate_kv_cache_memory(
            model_name, quantization, batch_size, sequence_length
        )
        activation_memory = self.calculate_activation_memory(
            model_name, batch_size, sequence_length
        )
        
        subtotal = model_memory + kv_cache + activation_memory
        buffer = subtotal * (self.safety_buffer - 1.0)
        total = subtotal + buffer
        
        return {
            "model_memory_gb": round(model_memory, 2),
            "kv_cache_gb": round(kv_cache, 2),
            "activation_memory_gb": round(activation_memory, 2),
            "safety_buffer_gb": round(buffer, 2),
            "total_vram_gb": round(total, 2)
        }
    
    def recommend_gpu(
        self,
        total_vram_required: float,
        prefer_latest: bool = True
    ) -> Tuple[str, int, Dict]:
        """
        Recommend GPU type and count based on VRAM requirements.
        
        Args:
            total_vram_required: Total VRAM needed in GB
            prefer_latest: Prefer latest generation GPUs
            
        Returns:
            Tuple of (gpu_name, gpu_count, gpu_specs)
        """
        available_gpus = list_available_gpus()
        
        # Sort GPUs by generation and VRAM
        gpu_options = []
        for gpu_name in available_gpus:
            specs = get_gpu_specs(gpu_name)
            vram = specs.get("vram_gb", 0)
            generation_priority = {
                "Hopper": 3,
                "Ada Lovelace": 2,
                "Ampere": 1
            }
            priority = generation_priority.get(specs.get("generation", ""), 0)
            
            if vram > 0:
                gpu_options.append({
                    "name": gpu_name,
                    "vram": vram,
                    "priority": priority if prefer_latest else -vram,
                    "specs": specs
                })
        
        # Sort by priority (descending) then by VRAM (descending)
        gpu_options.sort(key=lambda x: (-x["priority"], -x["vram"]))
        
        # Find the best fit
        for gpu_option in gpu_options:
            vram_per_gpu = gpu_option["vram"]
            gpus_needed = math.ceil(total_vram_required / vram_per_gpu)
            
            # Prefer configurations with fewer GPUs
            if gpus_needed <= 8:  # Reasonable limit
                return (
                    gpu_option["name"],
                    gpus_needed,
                    gpu_option["specs"]
                )
        
        # Fallback to highest VRAM GPU
        best_gpu = gpu_options[0]
        gpus_needed = math.ceil(total_vram_required / best_gpu["vram"])
        
        return (
            best_gpu["name"],
            gpus_needed,
            best_gpu["specs"]
        )
    
    def calculate_gpu_requirements(
        self,
        model_name: str,
        quantization: str,
        batch_size: int,
        sequence_length: int,
        redundancy_factor: float = 1.0,
        prefer_latest: bool = True
    ) -> Dict:
        """
        Complete GPU requirements calculation.
        
        Args:
            model_name: Name of the model
            quantization: Quantization type
            batch_size: Batch size for inference
            sequence_length: Maximum sequence length
            redundancy_factor: Multiplier for high availability (e.g., 2.0 for HA)
            prefer_latest: Prefer latest generation GPUs
            
        Returns:
            Complete GPU requirements dictionary
        """
        # Calculate VRAM breakdown
        vram_breakdown = self.calculate_total_vram(
            model_name, quantization, batch_size, sequence_length
        )
        
        total_vram = vram_breakdown["total_vram_gb"]
        
        # Get GPU recommendation
        gpu_name, gpu_count, gpu_specs = self.recommend_gpu(
            total_vram, prefer_latest
        )
        
        # Apply redundancy factor
        total_gpus = math.ceil(gpu_count * redundancy_factor)
        
        # Calculate total VRAM available
        total_vram_available = gpu_specs.get("vram_gb", 0) * total_gpus
        
        # Calculate utilization
        vram_utilization = (total_vram * redundancy_factor / total_vram_available * 100) if total_vram_available > 0 else 0
        
        return {
            "vram_breakdown": vram_breakdown,
            "recommended_gpu": gpu_name,
            "gpu_count_minimum": gpu_count,
            "gpu_count_with_redundancy": total_gpus,
            "total_vram_available_gb": round(total_vram_available, 2),
            "vram_utilization_percent": round(vram_utilization, 1),
            "gpu_specs": gpu_specs,
            "redundancy_factor": redundancy_factor
        }


def calculate_multi_gpu_efficiency(num_gpus: int) -> float:
    """
    Calculate efficiency factor for multi-GPU setups.
    Accounts for communication overhead.
    
    Args:
        num_gpus: Number of GPUs
        
    Returns:
        Efficiency factor (0.0 to 1.0)
    """
    if num_gpus == 1:
        return 1.0
    elif num_gpus == 2:
        return 0.95
    elif num_gpus <= 4:
        return 0.90
    elif num_gpus <= 8:
        return 0.85
    else:
        return 0.80

# Made with Bob

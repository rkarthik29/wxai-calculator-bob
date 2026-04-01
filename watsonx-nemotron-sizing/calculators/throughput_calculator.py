"""
Throughput and performance calculator.
Estimates tokens per second, latency, and request capacity.
"""

import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from typing import Dict
from config.model_specs import get_model_info, get_quantization_info
from config.gpu_specs import get_gpu_specs


class ThroughputCalculator:
    """Calculate throughput and performance metrics."""
    
    def __init__(self):
        self.overhead_factor = 0.7  # Account for framework overhead
        
    def calculate_theoretical_throughput(
        self,
        gpu_name: str,
        model_name: str,
        quantization: str
    ) -> float:
        """
        Calculate theoretical tokens per second per GPU.
        
        Args:
            gpu_name: Name of the GPU
            model_name: Name of the model
            quantization: Quantization type
            
        Returns:
            Theoretical tokens per second
        """
        gpu_specs = get_gpu_specs(gpu_name)
        model_info = get_model_info(model_name)
        quant_info = get_quantization_info(quantization)
        
        if not all([gpu_specs, model_info, quant_info]):
            return 0.0
        
        # Get TFLOPS based on quantization
        if quantization in ["FP32"]:
            tflops = gpu_specs.get("tflops_fp32", 0)
        else:
            tflops = gpu_specs.get("tflops_fp16", 0)
        
        parameters = model_info["parameters"]
        
        # Theoretical tokens/sec = (TFLOPS × 10^12) / (Parameters × 2)
        # The factor of 2 accounts for forward pass operations
        theoretical_tokens_per_sec = (tflops * 1e12) / (parameters * 2)
        
        return theoretical_tokens_per_sec
    
    def calculate_actual_throughput(
        self,
        gpu_name: str,
        model_name: str,
        quantization: str,
        batch_size: int,
        num_gpus: int = 1
    ) -> Dict[str, float]:
        """
        Calculate actual throughput considering efficiency factors.
        
        Args:
            gpu_name: Name of the GPU
            model_name: Name of the model
            quantization: Quantization type
            batch_size: Batch size for inference
            num_gpus: Number of GPUs
            
        Returns:
            Dictionary with throughput metrics
        """
        gpu_specs = get_gpu_specs(gpu_name)
        quant_info = get_quantization_info(quantization)
        
        if not all([gpu_specs, quant_info]):
            return {}
        
        # Get theoretical throughput
        theoretical = self.calculate_theoretical_throughput(
            gpu_name, model_name, quantization
        )
        
        # Apply efficiency factors
        quant_efficiency = quant_info.get("efficiency_factor", 0.7)
        
        # Batch efficiency (larger batches are more efficient up to a point)
        optimal_batch = gpu_specs.get("optimal_batch_size", 32)
        batch_efficiency = min(1.0, batch_size / optimal_batch)
        
        # Multi-GPU efficiency
        if num_gpus == 1:
            multi_gpu_efficiency = 1.0
        elif num_gpus == 2:
            multi_gpu_efficiency = 0.95
        elif num_gpus <= 4:
            multi_gpu_efficiency = 0.90
        elif num_gpus <= 8:
            multi_gpu_efficiency = 0.85
        else:
            multi_gpu_efficiency = 0.80
        
        # Calculate actual throughput
        actual_tokens_per_sec = (
            theoretical *
            quant_efficiency *
            batch_efficiency *
            multi_gpu_efficiency *
            self.overhead_factor *
            num_gpus
        )
        
        return {
            "theoretical_tokens_per_sec": round(theoretical, 2),
            "actual_tokens_per_sec_per_gpu": round(actual_tokens_per_sec / num_gpus, 2),
            "total_tokens_per_sec": round(actual_tokens_per_sec, 2),
            "quant_efficiency": quant_efficiency,
            "batch_efficiency": round(batch_efficiency, 2),
            "multi_gpu_efficiency": multi_gpu_efficiency
        }
    
    def calculate_latency(
        self,
        tokens_per_sec: float,
        input_tokens: int,
        output_tokens: int,
        batch_size: int = 1
    ) -> Dict[str, float]:
        """
        Calculate latency metrics.
        
        Args:
            tokens_per_sec: Throughput in tokens per second
            input_tokens: Number of input tokens
            output_tokens: Number of output tokens to generate
            batch_size: Batch size
            
        Returns:
            Dictionary with latency metrics in milliseconds
        """
        if tokens_per_sec <= 0:
            return {}
        
        # Time to first token (TTFT) - includes input processing
        # Roughly proportional to input length
        ttft_seconds = input_tokens / tokens_per_sec
        
        # Time per output token
        time_per_token_seconds = 1.0 / tokens_per_sec
        
        # Total generation time
        generation_time_seconds = output_tokens * time_per_token_seconds
        
        # Total latency
        total_latency_seconds = ttft_seconds + generation_time_seconds
        
        # Add network and queuing overhead (estimated)
        network_overhead_ms = 50  # 50ms for network round trip
        queuing_overhead_ms = 20 * batch_size  # Increases with batch size
        
        # Convert to milliseconds
        ttft_ms = ttft_seconds * 1000 + network_overhead_ms
        time_per_token_ms = time_per_token_seconds * 1000
        total_latency_ms = total_latency_seconds * 1000 + network_overhead_ms + queuing_overhead_ms
        
        return {
            "time_to_first_token_ms": round(ttft_ms, 2),
            "time_per_output_token_ms": round(time_per_token_ms, 2),
            "total_latency_ms": round(total_latency_ms, 2),
            "p50_latency_ms": round(total_latency_ms, 2),
            "p95_latency_ms": round(total_latency_ms * 1.5, 2),
            "p99_latency_ms": round(total_latency_ms * 2.0, 2)
        }
    
    def calculate_request_capacity(
        self,
        tokens_per_sec: float,
        avg_input_tokens: int,
        avg_output_tokens: int,
        target_latency_ms: float = 1000
    ) -> Dict[str, float]:
        """
        Calculate request handling capacity.
        
        Args:
            tokens_per_sec: Throughput in tokens per second
            avg_input_tokens: Average input tokens per request
            avg_output_tokens: Average output tokens per request
            target_latency_ms: Target latency in milliseconds
            
        Returns:
            Dictionary with capacity metrics
        """
        if tokens_per_sec <= 0:
            return {}
        
        # Total tokens per request
        total_tokens_per_request = avg_input_tokens + avg_output_tokens
        
        # Time per request in seconds
        time_per_request_seconds = total_tokens_per_request / tokens_per_sec
        
        # Requests per second (theoretical maximum)
        max_requests_per_sec = tokens_per_sec / total_tokens_per_request
        
        # Adjust for target latency
        target_latency_seconds = target_latency_ms / 1000
        if time_per_request_seconds > target_latency_seconds:
            # Need to reduce load to meet latency target
            sustainable_requests_per_sec = max_requests_per_sec * (target_latency_seconds / time_per_request_seconds)
        else:
            # Can handle more concurrent requests
            sustainable_requests_per_sec = max_requests_per_sec * 0.8  # 80% utilization for safety
        
        # Calculate concurrent request capacity
        concurrent_requests = sustainable_requests_per_sec * time_per_request_seconds
        
        return {
            "max_requests_per_second": round(max_requests_per_sec, 2),
            "sustainable_requests_per_second": round(sustainable_requests_per_sec, 2),
            "max_concurrent_requests": round(concurrent_requests, 1),
            "avg_time_per_request_ms": round(time_per_request_seconds * 1000, 2)
        }
    
    def calculate_complete_performance(
        self,
        gpu_name: str,
        model_name: str,
        quantization: str,
        batch_size: int,
        num_gpus: int,
        avg_input_tokens: int,
        avg_output_tokens: int,
        target_latency_ms: float = 1000
    ) -> Dict:
        """
        Calculate complete performance metrics.
        
        Returns:
            Complete performance dictionary
        """
        # Calculate throughput
        throughput = self.calculate_actual_throughput(
            gpu_name, model_name, quantization, batch_size, num_gpus
        )
        
        if not throughput:
            return {}
        
        tokens_per_sec = throughput["total_tokens_per_sec"]
        
        # Calculate latency
        latency = self.calculate_latency(
            tokens_per_sec, avg_input_tokens, avg_output_tokens, batch_size
        )
        
        # Calculate capacity
        capacity = self.calculate_request_capacity(
            tokens_per_sec, avg_input_tokens, avg_output_tokens, target_latency_ms
        )
        
        return {
            "throughput": throughput,
            "latency": latency,
            "capacity": capacity,
            "configuration": {
                "gpu_name": gpu_name,
                "model_name": model_name,
                "quantization": quantization,
                "batch_size": batch_size,
                "num_gpus": num_gpus
            }
        }


def estimate_scaling_requirements(
    current_rps: float,
    target_rps: float,
    current_gpus: int
) -> Dict[str, int]:
    """
    Estimate GPU scaling requirements.
    
    Args:
        current_rps: Current requests per second capacity
        target_rps: Target requests per second
        current_gpus: Current number of GPUs
        
    Returns:
        Scaling recommendations
    """
    if current_rps <= 0:
        return {}
    
    # Calculate scaling factor
    scaling_factor = target_rps / current_rps
    
    # Calculate required GPUs (with 20% buffer)
    required_gpus = int(current_gpus * scaling_factor * 1.2)
    
    # Additional GPUs needed
    additional_gpus = max(0, required_gpus - current_gpus)
    
    return {
        "current_gpus": current_gpus,
        "required_gpus": required_gpus,
        "additional_gpus_needed": additional_gpus,
        "scaling_factor": round(scaling_factor, 2)
    }

# Made with Bob

"""
Cost calculator for multi-cloud pricing comparison.
Calculates deployment costs across different cloud providers.
"""

import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from typing import Dict, List
from config.gpu_specs import (
    get_pricing, 
    get_storage_pricing, 
    get_network_pricing,
    WATSONX_PRICING,
    AWS_PRICING,
    AZURE_PRICING,
    GCP_PRICING
)


class CostCalculator:
    """Calculate deployment costs across cloud providers."""
    
    def __init__(self):
        self.hours_per_month = 730  # Average hours in a month
        self.months_per_year = 12
        
    def calculate_compute_cost(
        self,
        provider: str,
        gpu_name: str,
        num_gpus: int,
        pricing_model: str = "pay_as_you_go",
        hours_per_month: float = None
    ) -> Dict[str, float]:
        """
        Calculate compute costs for GPU instances.
        
        Args:
            provider: Cloud provider name
            gpu_name: GPU model name
            num_gpus: Number of GPUs
            pricing_model: Pricing model (pay_as_you_go, reserved_1yr, etc.)
            hours_per_month: Hours of usage per month (default: 730 for 24/7)
            
        Returns:
            Dictionary with cost breakdown
        """
        if hours_per_month is None:
            hours_per_month = self.hours_per_month
            
        # Get hourly rate
        hourly_rate = get_pricing(provider, gpu_name, pricing_model)
        
        # Calculate costs
        hourly_cost = hourly_rate * num_gpus
        monthly_cost = hourly_cost * hours_per_month
        annual_cost = monthly_cost * self.months_per_year
        
        return {
            "hourly_rate_per_gpu": round(hourly_rate, 4),
            "hourly_cost_total": round(hourly_cost, 2),
            "monthly_cost": round(monthly_cost, 2),
            "annual_cost": round(annual_cost, 2),
            "pricing_model": pricing_model
        }
    
    def calculate_storage_cost(
        self,
        provider: str,
        storage_gb: float,
        storage_type: str = "block_storage"
    ) -> Dict[str, float]:
        """
        Calculate storage costs.
        
        Args:
            provider: Cloud provider name
            storage_gb: Storage size in GB
            storage_type: Type of storage (block_storage, object_storage, etc.)
            
        Returns:
            Dictionary with storage costs
        """
        # Get storage pricing per GB per month
        price_per_gb = get_storage_pricing(provider, storage_type)
        
        monthly_cost = storage_gb * price_per_gb
        annual_cost = monthly_cost * self.months_per_year
        
        return {
            "storage_gb": storage_gb,
            "price_per_gb_monthly": round(price_per_gb, 4),
            "monthly_cost": round(monthly_cost, 2),
            "annual_cost": round(annual_cost, 2),
            "storage_type": storage_type
        }
    
    def calculate_network_cost(
        self,
        provider: str,
        egress_gb_per_month: float
    ) -> Dict[str, float]:
        """
        Calculate network egress costs.
        
        Args:
            provider: Cloud provider name
            egress_gb_per_month: Data egress in GB per month
            
        Returns:
            Dictionary with network costs
        """
        # Get network pricing per GB
        price_per_gb = get_network_pricing(provider)
        
        monthly_cost = egress_gb_per_month * price_per_gb
        annual_cost = monthly_cost * self.months_per_year
        
        return {
            "egress_gb_per_month": egress_gb_per_month,
            "price_per_gb": round(price_per_gb, 4),
            "monthly_cost": round(monthly_cost, 2),
            "annual_cost": round(annual_cost, 2)
        }
    
    def calculate_total_cost(
        self,
        provider: str,
        gpu_name: str,
        num_gpus: int,
        storage_gb: float,
        egress_gb_per_month: float,
        pricing_model: str = "pay_as_you_go",
        hours_per_month: float = None
    ) -> Dict:
        """
        Calculate total deployment cost.
        
        Returns:
            Complete cost breakdown
        """
        # Calculate individual components
        compute = self.calculate_compute_cost(
            provider, gpu_name, num_gpus, pricing_model, hours_per_month
        )
        
        storage = self.calculate_storage_cost(
            provider, storage_gb, "block_storage"
        )
        
        network = self.calculate_network_cost(
            provider, egress_gb_per_month
        )
        
        # Calculate totals
        monthly_total = (
            compute["monthly_cost"] +
            storage["monthly_cost"] +
            network["monthly_cost"]
        )
        
        annual_total = (
            compute["annual_cost"] +
            storage["annual_cost"] +
            network["annual_cost"]
        )
        
        return {
            "provider": provider,
            "compute_costs": compute,
            "storage_costs": storage,
            "network_costs": network,
            "monthly_total": round(monthly_total, 2),
            "annual_total": round(annual_total, 2),
            "configuration": {
                "gpu_name": gpu_name,
                "num_gpus": num_gpus,
                "storage_gb": storage_gb,
                "pricing_model": pricing_model
            }
        }
    
    def calculate_cost_per_request(
        self,
        monthly_cost: float,
        requests_per_second: float
    ) -> Dict[str, float]:
        """
        Calculate cost per request and per million requests.
        
        Args:
            monthly_cost: Total monthly cost
            requests_per_second: Sustained requests per second
            
        Returns:
            Cost per request metrics
        """
        # Calculate total requests per month
        seconds_per_month = self.hours_per_month * 3600
        requests_per_month = requests_per_second * seconds_per_month
        
        if requests_per_month > 0:
            cost_per_request = monthly_cost / requests_per_month
            cost_per_million = cost_per_request * 1_000_000
        else:
            cost_per_request = 0
            cost_per_million = 0
        
        return {
            "requests_per_month": round(requests_per_month, 0),
            "cost_per_request": round(cost_per_request, 6),
            "cost_per_million_requests": round(cost_per_million, 2)
        }
    
    def compare_providers(
        self,
        gpu_name: str,
        num_gpus: int,
        storage_gb: float,
        egress_gb_per_month: float,
        pricing_model: str = "pay_as_you_go",
        requests_per_second: float = 0
    ) -> List[Dict]:
        """
        Compare costs across all cloud providers.
        
        Returns:
            List of cost breakdowns for each provider, sorted by monthly cost
        """
        providers = ["watsonx.ai", "AWS", "Azure", "GCP"]
        comparisons = []
        
        for provider in providers:
            try:
                cost_breakdown = self.calculate_total_cost(
                    provider,
                    gpu_name,
                    num_gpus,
                    storage_gb,
                    egress_gb_per_month,
                    pricing_model
                )
                
                # Add cost per request if provided
                if requests_per_second > 0:
                    cost_per_request = self.calculate_cost_per_request(
                        cost_breakdown["monthly_total"],
                        requests_per_second
                    )
                    cost_breakdown["cost_per_request"] = cost_per_request
                
                comparisons.append(cost_breakdown)
            except Exception as e:
                # Skip provider if pricing not available
                continue
        
        # Sort by monthly cost
        comparisons.sort(key=lambda x: x["monthly_total"])
        
        return comparisons
    
    def calculate_savings(
        self,
        pay_as_you_go_cost: float,
        reserved_cost: float
    ) -> Dict[str, float]:
        """
        Calculate savings from reserved instances.
        
        Args:
            pay_as_you_go_cost: Cost with pay-as-you-go pricing
            reserved_cost: Cost with reserved pricing
            
        Returns:
            Savings metrics
        """
        savings_amount = pay_as_you_go_cost - reserved_cost
        savings_percent = (savings_amount / pay_as_you_go_cost * 100) if pay_as_you_go_cost > 0 else 0
        
        return {
            "pay_as_you_go_cost": round(pay_as_you_go_cost, 2),
            "reserved_cost": round(reserved_cost, 2),
            "savings_amount": round(savings_amount, 2),
            "savings_percent": round(savings_percent, 1)
        }
    
    def calculate_tco(
        self,
        provider: str,
        gpu_name: str,
        num_gpus: int,
        storage_gb: float,
        egress_gb_per_month: float,
        years: int = 3,
        growth_rate: float = 0.0
    ) -> Dict:
        """
        Calculate Total Cost of Ownership (TCO) over multiple years.
        
        Args:
            provider: Cloud provider name
            gpu_name: GPU model name
            num_gpus: Number of GPUs
            storage_gb: Storage size in GB
            egress_gb_per_month: Data egress per month
            years: Number of years for TCO calculation
            growth_rate: Annual growth rate for resources (e.g., 0.2 for 20%)
            
        Returns:
            TCO breakdown by year
        """
        yearly_costs = []
        cumulative_cost = 0
        
        for year in range(1, years + 1):
            # Apply growth rate
            year_multiplier = (1 + growth_rate) ** (year - 1)
            year_gpus = int(num_gpus * year_multiplier)
            year_storage = storage_gb * year_multiplier
            year_egress = egress_gb_per_month * year_multiplier
            
            # Calculate year cost
            year_cost = self.calculate_total_cost(
                provider,
                gpu_name,
                year_gpus,
                year_storage,
                year_egress,
                "pay_as_you_go"
            )
            
            cumulative_cost += year_cost["annual_total"]
            
            yearly_costs.append({
                "year": year,
                "num_gpus": year_gpus,
                "annual_cost": year_cost["annual_total"],
                "cumulative_cost": round(cumulative_cost, 2)
            })
        
        return {
            "provider": provider,
            "years": years,
            "growth_rate": growth_rate,
            "yearly_breakdown": yearly_costs,
            "total_tco": round(cumulative_cost, 2)
        }


def get_pricing_models_for_provider(provider: str) -> List[str]:
    """
    Get available pricing models for a provider.
    
    Args:
        provider: Cloud provider name
        
    Returns:
        List of available pricing model names
    """
    pricing_map = {
        "watsonx.ai": ["pay_as_you_go", "reserved_1yr", "reserved_3yr"],
        "AWS": ["on_demand", "reserved_1yr", "reserved_3yr", "spot"],
        "Azure": ["pay_as_you_go", "reserved_1yr", "reserved_3yr", "spot"],
        "GCP": ["on_demand", "committed_1yr", "committed_3yr", "preemptible"]
    }
    
    return pricing_map.get(provider, ["pay_as_you_go"])

# Made with Bob

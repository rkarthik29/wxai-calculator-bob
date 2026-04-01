"""
Watsonx.ai Nemotron Model Deployment Sizing Calculator
A comprehensive Streamlit application for sizing GPU deployments
"""

import streamlit as st
import sys
import os

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config.model_specs import (
    list_available_models,
    list_quantization_types,
    list_deployment_scenarios,
    get_model_info,
    get_deployment_info
)
from config.gpu_specs import list_available_gpus
from calculators.gpu_calculator import GPUCalculator
from calculators.throughput_calculator import ThroughputCalculator
from calculators.cost_calculator import CostCalculator, get_pricing_models_for_provider
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px

# Page configuration
st.set_page_config(
    page_title="Watsonx.ai Nemotron Sizing Calculator",
    page_icon="🚀",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #0f62fe;
        margin-bottom: 1rem;
    }
    .sub-header {
        font-size: 1.5rem;
        font-weight: 600;
        color: #161616;
        margin-top: 2rem;
        margin-bottom: 1rem;
    }
    .metric-card {
        background-color: #f4f4f4;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #0f62fe;
    }
    .info-box {
        background-color: #e5f6ff;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #0043ce;
        margin: 1rem 0;
    }
    .warning-box {
        background-color: #fff1e6;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #ff832b;
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)

# Initialize calculators
@st.cache_resource
def get_calculators():
    return {
        'gpu': GPUCalculator(),
        'throughput': ThroughputCalculator(),
        'cost': CostCalculator()
    }

calculators = get_calculators()

# Header
st.markdown('<div class="main-header">🚀 Watsonx.ai Nemotron Deployment Sizing Calculator</div>', unsafe_allow_html=True)
st.markdown("**Comprehensive GPU sizing and cost estimation for NVIDIA Nemotron super models**")

# Sidebar - Input Configuration
st.sidebar.header("⚙️ Configuration")

# Model Configuration Section
st.sidebar.markdown("### 🤖 Model Configuration")
model_name = st.sidebar.selectbox(
    "Model Size",
    options=list_available_models(),
    help="Select the Nemotron model variant"
)

model_info = get_model_info(model_name)
st.sidebar.info(f"**Parameters:** {model_info['parameters']:,}\n\n**Context Length:** {model_info['context_length']:,} tokens")

quantization = st.sidebar.selectbox(
    "Quantization",
    options=list_quantization_types(),
    index=1,  # Default to FP16
    help="Lower precision reduces memory but may impact quality"
)

batch_size = st.sidebar.slider(
    "Batch Size",
    min_value=1,
    max_value=128,
    value=32,
    help="Number of requests processed simultaneously"
)

# Workload Parameters Section
st.sidebar.markdown("### 📊 Workload Parameters")
requests_per_second = st.sidebar.number_input(
    "Expected Requests/Second",
    min_value=0.1,
    max_value=10000.0,
    value=10.0,
    step=0.1,
    help="Average sustained request rate"
)

avg_input_tokens = st.sidebar.slider(
    "Average Input Tokens",
    min_value=10,
    max_value=32768,
    value=512,
    help="Average number of input tokens per request"
)

avg_output_tokens = st.sidebar.slider(
    "Average Output Tokens",
    min_value=10,
    max_value=4096,
    value=256,
    help="Average number of output tokens per request"
)

# Deployment Scenario Section
st.sidebar.markdown("### 🎯 Deployment Scenario")
deployment_scenario = st.sidebar.selectbox(
    "Environment",
    options=list_deployment_scenarios(),
    index=2,  # Default to Production
    help="Determines availability and redundancy requirements"
)

deployment_info = get_deployment_info(deployment_scenario)
redundancy_factor = deployment_info['redundancy_factor']

st.sidebar.info(f"**Availability Target:** {deployment_info['availability_target']*100}%\n\n**Redundancy Factor:** {redundancy_factor}x")

# Pricing Configuration
st.sidebar.markdown("### 💰 Pricing Options")
pricing_model = st.sidebar.selectbox(
    "Pricing Model",
    options=["pay_as_you_go", "reserved_1yr", "reserved_3yr"],
    help="Select pricing commitment level"
)

# Calculate button
calculate_button = st.sidebar.button("🔍 Calculate Sizing", type="primary", use_container_width=True)

# Main content area
if calculate_button:
    with st.spinner("Calculating optimal deployment configuration..."):
        
        # Calculate GPU requirements
        gpu_calc = calculators['gpu']
        gpu_requirements = gpu_calc.calculate_gpu_requirements(
            model_name=model_name,
            quantization=quantization,
            batch_size=batch_size,
            sequence_length=max(avg_input_tokens, avg_output_tokens),
            redundancy_factor=redundancy_factor,
            prefer_latest=True
        )
        
        # Get recommended GPU details
        recommended_gpu = gpu_requirements['recommended_gpu']
        num_gpus = gpu_requirements['gpu_count_with_redundancy']
        
        # Calculate throughput and performance
        throughput_calc = calculators['throughput']
        performance = throughput_calc.calculate_complete_performance(
            gpu_name=recommended_gpu,
            model_name=model_name,
            quantization=quantization,
            batch_size=batch_size,
            num_gpus=num_gpus,
            avg_input_tokens=avg_input_tokens,
            avg_output_tokens=avg_output_tokens,
            target_latency_ms=deployment_info['latency_target_p99']
        )
        
        # Calculate storage requirements (model + operational)
        model_size_gb = gpu_requirements['vram_breakdown']['model_memory_gb']
        storage_gb = model_size_gb * 2 + 100  # Model + checkpoints + operational storage
        
        # Estimate network egress (rough estimate based on request volume)
        egress_gb_per_month = requests_per_second * (avg_output_tokens / 1000) * 730 * 3600 / 1024
        
        # Calculate costs for all providers
        cost_calc = calculators['cost']
        cost_comparisons = cost_calc.compare_providers(
            gpu_name=recommended_gpu,
            num_gpus=num_gpus,
            storage_gb=storage_gb,
            egress_gb_per_month=egress_gb_per_month,
            pricing_model=pricing_model,
            requests_per_second=requests_per_second
        )
        
        # Display Results
        st.markdown('<div class="sub-header">📋 Sizing Recommendations</div>', unsafe_allow_html=True)
        
        # Hardware Recommendations
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric(
                label="Recommended GPU",
                value=recommended_gpu,
                help="Best GPU for your workload"
            )
        
        with col2:
            st.metric(
                label="GPU Count",
                value=f"{num_gpus} GPUs",
                delta=f"{gpu_requirements['gpu_count_minimum']} minimum",
                help="Includes redundancy for high availability"
            )
        
        with col3:
            st.metric(
                label="Total VRAM",
                value=f"{gpu_requirements['total_vram_available_gb']} GB",
                delta=f"{gpu_requirements['vram_utilization_percent']}% utilized",
                help="Total GPU memory available"
            )
        
        with col4:
            st.metric(
                label="Storage Required",
                value=f"{storage_gb:.0f} GB",
                help="Model files and operational storage"
            )
        
        # VRAM Breakdown
        st.markdown("#### 💾 VRAM Breakdown")
        vram_data = gpu_requirements['vram_breakdown']
        
        col1, col2 = st.columns([2, 1])
        
        with col1:
            # Create pie chart for VRAM breakdown
            fig_vram = go.Figure(data=[go.Pie(
                labels=['Model Weights', 'KV Cache', 'Activations', 'Safety Buffer'],
                values=[
                    vram_data['model_memory_gb'],
                    vram_data['kv_cache_gb'],
                    vram_data['activation_memory_gb'],
                    vram_data['safety_buffer_gb']
                ],
                hole=0.3,
                marker_colors=['#0f62fe', '#8a3ffc', '#33b1ff', '#24a148']
            )])
            fig_vram.update_layout(
                title="VRAM Allocation",
                height=300,
                showlegend=True
            )
            st.plotly_chart(fig_vram, use_container_width=True)
        
        with col2:
            st.markdown("**Memory Details:**")
            for key, value in vram_data.items():
                label = key.replace('_', ' ').title()
                st.write(f"• {label}: **{value} GB**")
        
        # Performance Metrics
        st.markdown('<div class="sub-header">⚡ Performance Estimates</div>', unsafe_allow_html=True)
        
        throughput_metrics = performance['throughput']
        latency_metrics = performance['latency']
        capacity_metrics = performance['capacity']
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric(
                label="Throughput",
                value=f"{throughput_metrics['total_tokens_per_sec']:.0f}",
                delta="tokens/sec",
                help="Total token generation rate"
            )
        
        with col2:
            st.metric(
                label="Requests/Second",
                value=f"{capacity_metrics['sustainable_requests_per_second']:.1f}",
                help="Sustained request handling capacity"
            )
        
        with col3:
            st.metric(
                label="P99 Latency",
                value=f"{latency_metrics['p99_latency_ms']:.0f} ms",
                help="99th percentile latency"
            )
        
        with col4:
            st.metric(
                label="Concurrent Requests",
                value=f"{capacity_metrics['max_concurrent_requests']:.0f}",
                help="Maximum concurrent request capacity"
            )
        
        # Latency breakdown
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("**Latency Breakdown:**")
            st.write(f"• Time to First Token: **{latency_metrics['time_to_first_token_ms']:.0f} ms**")
            st.write(f"• Time per Output Token: **{latency_metrics['time_per_output_token_ms']:.2f} ms**")
            st.write(f"• P50 Latency: **{latency_metrics['p50_latency_ms']:.0f} ms**")
            st.write(f"• P95 Latency: **{latency_metrics['p95_latency_ms']:.0f} ms**")
        
        with col2:
            st.markdown("**Efficiency Factors:**")
            st.write(f"• Quantization Efficiency: **{throughput_metrics['quant_efficiency']*100:.0f}%**")
            st.write(f"• Batch Efficiency: **{throughput_metrics['batch_efficiency']*100:.0f}%**")
            st.write(f"• Multi-GPU Efficiency: **{throughput_metrics['multi_gpu_efficiency']*100:.0f}%**")
        
        # Cost Comparison
        st.markdown('<div class="sub-header">💰 Cost Comparison</div>', unsafe_allow_html=True)
        
        if cost_comparisons:
            # Create comparison table
            comparison_data = []
            for comp in cost_comparisons:
                comparison_data.append({
                    'Provider': comp['provider'],
                    'Monthly Cost': f"${comp['monthly_total']:,.2f}",
                    'Annual Cost': f"${comp['annual_total']:,.2f}",
                    'Cost per 1M Requests': f"${comp.get('cost_per_request', {}).get('cost_per_million_requests', 0):,.2f}" if 'cost_per_request' in comp else "N/A"
                })
            
            df_comparison = pd.DataFrame(comparison_data)
            st.dataframe(df_comparison, use_container_width=True, hide_index=True)
            
            # Cost comparison chart
            fig_cost = go.Figure()
            
            providers = [c['provider'] for c in cost_comparisons]
            monthly_costs = [c['monthly_total'] for c in cost_comparisons]
            annual_costs = [c['annual_total'] for c in cost_comparisons]
            
            fig_cost.add_trace(go.Bar(
                name='Monthly Cost',
                x=providers,
                y=monthly_costs,
                marker_color='#0f62fe'
            ))
            
            fig_cost.add_trace(go.Bar(
                name='Annual Cost',
                x=providers,
                y=annual_costs,
                marker_color='#8a3ffc',
                visible='legendonly'
            ))
            
            fig_cost.update_layout(
                title="Cost Comparison by Provider",
                xaxis_title="Cloud Provider",
                yaxis_title="Cost (USD)",
                barmode='group',
                height=400
            )
            
            st.plotly_chart(fig_cost, use_container_width=True)
            
            # Detailed cost breakdown for cheapest provider
            st.markdown("#### 📊 Detailed Cost Breakdown (Lowest Cost Provider)")
            cheapest = cost_comparisons[0]
            
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.markdown("**Compute Costs:**")
                compute = cheapest['compute_costs']
                st.write(f"• Hourly Rate: **${compute['hourly_cost_total']:.2f}**")
                st.write(f"• Monthly: **${compute['monthly_cost']:,.2f}**")
                st.write(f"• Annual: **${compute['annual_cost']:,.2f}**")
            
            with col2:
                st.markdown("**Storage Costs:**")
                storage = cheapest['storage_costs']
                st.write(f"• Storage: **{storage['storage_gb']:.0f} GB**")
                st.write(f"• Monthly: **${storage['monthly_cost']:.2f}**")
                st.write(f"• Annual: **${storage['annual_cost']:.2f}**")
            
            with col3:
                st.markdown("**Network Costs:**")
                network = cheapest['network_costs']
                st.write(f"• Egress: **{network['egress_gb_per_month']:.0f} GB/month**")
                st.write(f"• Monthly: **${network['monthly_cost']:.2f}**")
                st.write(f"• Annual: **${network['annual_cost']:.2f}**")
            
            # Savings comparison
            if pricing_model != "pay_as_you_go":
                st.markdown("#### 💡 Savings with Reserved Pricing")
                
                # Calculate pay-as-you-go cost for comparison
                payg_comparisons = cost_calc.compare_providers(
                    gpu_name=recommended_gpu,
                    num_gpus=num_gpus,
                    storage_gb=storage_gb,
                    egress_gb_per_month=egress_gb_per_month,
                    pricing_model="pay_as_you_go",
                    requests_per_second=requests_per_second
                )
                
                if payg_comparisons:
                    savings_data = []
                    for i, comp in enumerate(cost_comparisons):
                        provider = comp['provider']
                        payg_cost = next((c['monthly_total'] for c in payg_comparisons if c['provider'] == provider), 0)
                        reserved_cost = comp['monthly_total']
                        
                        if payg_cost > 0:
                            savings = cost_calc.calculate_savings(payg_cost, reserved_cost)
                            savings_data.append({
                                'Provider': provider,
                                'Pay-as-you-go': f"${payg_cost:,.2f}",
                                'Reserved': f"${reserved_cost:,.2f}",
                                'Monthly Savings': f"${savings['savings_amount']:,.2f}",
                                'Savings %': f"{savings['savings_percent']:.1f}%"
                            })
                    
                    if savings_data:
                        df_savings = pd.DataFrame(savings_data)
                        st.dataframe(df_savings, use_container_width=True, hide_index=True)
        
        # Recommendations and Warnings
        st.markdown('<div class="sub-header">💡 Recommendations</div>', unsafe_allow_html=True)
        
        # Check if configuration meets requirements
        actual_rps = capacity_metrics['sustainable_requests_per_second']
        
        if actual_rps < requests_per_second:
            st.markdown(f"""
            <div class="warning-box">
            ⚠️ <strong>Warning:</strong> The current configuration can handle {actual_rps:.1f} requests/second, 
            which is below your target of {requests_per_second:.1f} requests/second. 
            Consider increasing the batch size or adding more GPUs.
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown(f"""
            <div class="info-box">
            ✅ <strong>Configuration meets requirements:</strong> Can handle {actual_rps:.1f} requests/second 
            (target: {requests_per_second:.1f} requests/second)
            </div>
            """, unsafe_allow_html=True)
        
        # Additional recommendations
        recommendations = []
        
        if gpu_requirements['vram_utilization_percent'] > 90:
            recommendations.append("• Consider using a GPU with more VRAM to avoid memory pressure")
        
        if batch_size < 16:
            recommendations.append("• Increasing batch size could improve throughput efficiency")
        
        if num_gpus > 4:
            recommendations.append("• Multi-GPU setup detected. Ensure proper network connectivity (NVLink/InfiniBand)")
        
        if quantization == "FP32":
            recommendations.append("• Consider FP16 or INT8 quantization to reduce memory usage and improve performance")
        
        if recommendations:
            st.markdown("**Optimization Suggestions:**")
            for rec in recommendations:
                st.markdown(rec)
        
        # Export options
        st.markdown('<div class="sub-header">📥 Export Results</div>', unsafe_allow_html=True)
        
        col1, col2 = st.columns(2)
        
        with col1:
            # Prepare summary for export
            summary_text = f"""
WATSONX.AI NEMOTRON DEPLOYMENT SIZING REPORT
============================================

Configuration:
- Model: {model_name}
- Quantization: {quantization}
- Batch Size: {batch_size}
- Deployment: {deployment_scenario}

Hardware Recommendations:
- GPU: {recommended_gpu}
- GPU Count: {num_gpus}
- Total VRAM: {gpu_requirements['total_vram_available_gb']} GB
- Storage: {storage_gb:.0f} GB

Performance:
- Throughput: {throughput_metrics['total_tokens_per_sec']:.0f} tokens/sec
- Requests/Second: {capacity_metrics['sustainable_requests_per_second']:.1f}
- P99 Latency: {latency_metrics['p99_latency_ms']:.0f} ms

Cost (Lowest Provider - {cost_comparisons[0]['provider']}):
- Monthly: ${cost_comparisons[0]['monthly_total']:,.2f}
- Annual: ${cost_comparisons[0]['annual_total']:,.2f}
- Per 1M Requests: ${cost_comparisons[0].get('cost_per_request', {}).get('cost_per_million_requests', 0):,.2f}
"""
            
            st.download_button(
                label="📄 Download Summary (TXT)",
                data=summary_text,
                file_name="nemotron_sizing_report.txt",
                mime="text/plain"
            )
        
        with col2:
            # Export cost comparison as CSV
            if cost_comparisons:
                csv_data = pd.DataFrame(comparison_data).to_csv(index=False)
                st.download_button(
                    label="📊 Download Cost Comparison (CSV)",
                    data=csv_data,
                    file_name="cost_comparison.csv",
                    mime="text/csv"
                )

else:
    # Initial state - show instructions
    st.markdown("""
    <div class="info-box">
    <h3>👋 Welcome to the Watsonx.ai Nemotron Sizing Calculator!</h3>
    
    This tool helps you:
    - 🎯 Determine optimal GPU requirements for Nemotron model deployments
    - ⚡ Estimate performance metrics (throughput, latency, capacity)
    - 💰 Compare costs across IBM watsonx.ai, AWS, Azure, and GCP
    - 📊 Make informed decisions about model quantization and batch sizes
    
    <h4>Getting Started:</h4>
    1. Configure your model settings in the left sidebar
    2. Set your expected workload parameters
    3. Choose your deployment scenario
    4. Click "Calculate Sizing" to see recommendations
    
    <h4>Key Features:</h4>
    - Support for Nemotron 8B, 70B, and 340B parameter models
    - Multiple quantization options (FP32, FP16, INT8, INT4)
    - Multi-cloud pricing comparison
    - Detailed VRAM and performance analysis
    - Export results for documentation
    </div>
    """, unsafe_allow_html=True)
    
    # Show example configurations
    st.markdown("### 📚 Example Configurations")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("""
        **Development/Testing**
        - Model: Nemotron-8B
        - Quantization: INT8
        - Batch Size: 16
        - Scenario: Development
        - Expected: ~5 RPS
        """)
    
    with col2:
        st.markdown("""
        **Production (Medium)**
        - Model: Nemotron-70B
        - Quantization: FP16
        - Batch Size: 32
        - Scenario: Production
        - Expected: ~50 RPS
        """)
    
    with col3:
        st.markdown("""
        **Enterprise (High Scale)**
        - Model: Nemotron-340B
        - Quantization: FP16
        - Batch Size: 64
        - Scenario: Production-HA
        - Expected: ~100+ RPS
        """)

# Footer
st.markdown("---")
st.markdown("""
<div style="text-align: center; color: #666; font-size: 0.9rem;">
    <p>Watsonx.ai Nemotron Sizing Calculator | Built with Streamlit</p>
    <p>⚠️ Cost estimates are approximate. Consult cloud provider pricing for exact rates.</p>
</div>
""", unsafe_allow_html=True)

# Made with Bob

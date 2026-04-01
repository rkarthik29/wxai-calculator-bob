# Watsonx.ai Nemotron Model Deployment Sizing Calculator

A comprehensive Streamlit application for sizing GPU deployments of NVIDIA's Nemotron super models on IBM watsonx.ai and other cloud platforms.

![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=Streamlit&logoColor=white)
![Python](https://img.shields.io/badge/Python-3.9+-3776AB?style=for-the-badge&logo=python&logoColor=white)

## 🚀 Features

### Comprehensive Sizing Analysis
- **GPU Requirements**: Calculate VRAM needs, GPU count, and hardware recommendations
- **Performance Estimates**: Throughput, latency (P50/P95/P99), and request capacity
- **Multi-Cloud Pricing**: Compare costs across IBM watsonx.ai, AWS, Azure, and GCP
- **Storage & Network**: Estimate storage requirements and network egress costs

### Model Support
- **Nemotron-8B**: 8 billion parameters - suitable for most general tasks
- **Nemotron-70B**: 70 billion parameters - high performance for complex tasks
- **Nemotron-340B**: 340 billion parameters - state-of-the-art performance

### Quantization Options
- **FP32**: Full precision (highest quality, largest memory)
- **FP16**: Half precision (excellent quality, 50% memory reduction)
- **INT8**: 8-bit quantization (good quality, 75% memory reduction)
- **INT4**: 4-bit quantization (acceptable quality, 87.5% memory reduction)

### Deployment Scenarios
- **Development**: 95% availability, cost-optimized
- **Staging**: 99% availability, balanced configuration
- **Production**: 99.9% availability, high performance
- **Production-HA**: 99.99% availability, disaster recovery enabled

## 📋 Prerequisites

- Python 3.9 or higher
- pip (Python package manager)

## 🛠️ Installation

### 1. Clone or Download the Repository

```bash
cd watsonx-nemotron-sizing
```

### 2. Create a Virtual Environment (Recommended)

```bash
# On macOS/Linux
python3 -m venv venv
source venv/bin/activate

# On Windows
python -m venv venv
venv\Scripts\activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

## 🎯 Usage

### Running the Application

```bash
streamlit run app.py
```

The application will open in your default web browser at `http://localhost:8501`

### Using the Calculator

1. **Configure Model Settings** (Left Sidebar)
   - Select model size (8B, 70B, or 340B)
   - Choose quantization type
   - Set batch size

2. **Set Workload Parameters**
   - Expected requests per second
   - Average input/output token lengths
   - Concurrent users (optional)

3. **Choose Deployment Scenario**
   - Development, Staging, Production, or Production-HA
   - Affects redundancy and availability requirements

4. **Select Pricing Model**
   - Pay-as-you-go
   - Reserved 1-year
   - Reserved 3-year

5. **Calculate Sizing**
   - Click "Calculate Sizing" button
   - Review recommendations and cost comparisons

### Example Configurations

#### Development/Testing
```
Model: Nemotron-8B
Quantization: INT8
Batch Size: 16
Requests/Second: 5
Scenario: Development
```

#### Production (Medium Scale)
```
Model: Nemotron-70B
Quantization: FP16
Batch Size: 32
Requests/Second: 50
Scenario: Production
```

#### Enterprise (High Scale)
```
Model: Nemotron-340B
Quantization: FP16
Batch Size: 64
Requests/Second: 100+
Scenario: Production-HA
```

## 📊 Understanding the Results

### Hardware Recommendations
- **Recommended GPU**: Best GPU type for your workload
- **GPU Count**: Number of GPUs needed (includes redundancy)
- **Total VRAM**: Total GPU memory available
- **Storage Required**: Model files and operational storage

### VRAM Breakdown
- **Model Weights**: Memory for model parameters
- **KV Cache**: Memory for attention key-value cache
- **Activations**: Memory for intermediate computations
- **Safety Buffer**: 20% buffer for stability

### Performance Metrics
- **Throughput**: Total tokens generated per second
- **Requests/Second**: Sustained request handling capacity
- **P99 Latency**: 99th percentile response time
- **Concurrent Requests**: Maximum simultaneous requests

### Cost Comparison
- **Monthly Cost**: Total monthly deployment cost
- **Annual Cost**: Projected annual cost
- **Cost per 1M Requests**: Unit economics
- **Provider Comparison**: Side-by-side cost analysis

## 🏗️ Project Structure

```
watsonx-nemotron-sizing/
├── app.py                          # Main Streamlit application
├── requirements.txt                # Python dependencies
├── README.md                       # This file
├── config/
│   ├── __init__.py
│   ├── model_specs.py             # Nemotron model specifications
│   └── gpu_specs.py               # GPU hardware and pricing data
├── calculators/
│   ├── __init__.py
│   ├── gpu_calculator.py          # GPU requirements calculations
│   ├── throughput_calculator.py   # Performance estimations
│   └── cost_calculator.py         # Pricing calculations
└── utils/                          # Utility functions (future)
```

## 🔧 Configuration

### Model Specifications
Model specifications are defined in `config/model_specs.py`:
- Parameter counts
- Architecture details (hidden size, layers, etc.)
- Context length
- Deployment scenarios

### GPU Specifications
GPU specifications and pricing are in `config/gpu_specs.py`:
- VRAM capacity
- Compute capabilities (TFLOPS)
- Memory bandwidth
- Pricing by provider and model

### Customizing Pricing
To update pricing information:
1. Edit `config/gpu_specs.py`
2. Modify the pricing dictionaries for each provider
3. Restart the application

## 📈 Calculation Methodology

### VRAM Calculation
```
Base Model Memory = Parameters × Bytes per Parameter
KV Cache = Batch Size × Sequence Length × Hidden Size × Layers × 2
Activations = Batch Size × Sequence Length × Hidden Size × Overhead
Total VRAM = Base + KV Cache + Activations + 20% Buffer
```

### Throughput Estimation
```
Theoretical Tokens/Sec = (GPU TFLOPS × 10^12) / (Parameters × 2)
Actual Tokens/Sec = Theoretical × Efficiency Factors
```

### Cost Calculation
```
Hourly Cost = (Num GPUs × GPU Rate) + Storage + Network
Monthly Cost = Hourly Cost × 730 hours
Cost per Request = Monthly Cost / Total Requests
```

## 🎨 Features in Detail

### Interactive Visualizations
- **VRAM Breakdown**: Pie chart showing memory allocation
- **Cost Comparison**: Bar charts comparing providers
- **Performance Metrics**: Real-time metric cards

### Export Capabilities
- **Text Summary**: Download complete sizing report
- **CSV Export**: Cost comparison data for analysis
- **Configuration Sharing**: Save and share configurations

### Smart Recommendations
- Automatic GPU selection based on requirements
- Optimization suggestions for efficiency
- Warning alerts for under-provisioned configurations
- Scaling recommendations for growth

## ⚠️ Important Notes

1. **Cost Estimates**: Prices are approximate and based on public pricing. Consult cloud providers for exact rates and enterprise discounts.

2. **Performance Estimates**: Actual performance may vary based on:
   - Model implementation details
   - Framework optimizations
   - Network conditions
   - Workload characteristics

3. **VRAM Calculations**: Include safety buffers. Actual requirements may vary based on:
   - Specific model architecture
   - Framework overhead
   - Batch processing strategy

4. **Pricing Models**: Reserved instance pricing requires upfront commitment. Evaluate your long-term needs before committing.

## 🐛 Troubleshooting

### Application Won't Start
```bash
# Ensure all dependencies are installed
pip install -r requirements.txt --upgrade

# Check Python version
python --version  # Should be 3.9+
```

### Import Errors
```bash
# Ensure you're in the correct directory
cd watsonx-nemotron-sizing

# Run from the project root
streamlit run app.py
```

### Calculation Errors
- Verify input values are within reasonable ranges
- Check that model and GPU selections are valid
- Review browser console for detailed error messages

## 🤝 Contributing

Contributions are welcome! Areas for improvement:
- Additional model support (Llama, Mistral, etc.)
- More cloud providers
- Advanced optimization recommendations
- Historical cost tracking
- API integration for real-time pricing

## 📝 License

This project is provided as-is for educational and planning purposes.

## 🔗 Resources

- [IBM watsonx.ai Documentation](https://www.ibm.com/products/watsonx-ai)
- [NVIDIA Nemotron Models](https://www.nvidia.com/en-us/ai-data-science/products/nemotron/)
- [Streamlit Documentation](https://docs.streamlit.io/)

## 📧 Support

For questions or issues:
1. Check the troubleshooting section
2. Review the example configurations
3. Consult the calculation methodology

## 🎯 Roadmap

Future enhancements:
- [ ] Multi-model comparison
- [ ] Custom hardware configurations
- [ ] ROI calculator
- [ ] Deployment templates (Terraform, CloudFormation)
- [ ] Historical cost tracking
- [ ] API mode for automation
- [ ] Advanced optimization engine

---

**Note**: This calculator provides estimates for planning purposes. Always validate with actual deployments and consult with cloud providers for production planning.
# Quick Start Guide

Get the Watsonx.ai Nemotron Sizing Calculator running in 5 minutes!

## 🚀 Quick Installation

### Step 1: Navigate to the Project Directory
```bash
cd watsonx-nemotron-sizing
```

### Step 2: Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 3: Run the Application
```bash
streamlit run app.py
```

The app will automatically open in your browser at `http://localhost:8501`

## 📱 First Calculation

### Example 1: Small Development Setup
1. **Model Configuration**
   - Model Size: `Nemotron-8B`
   - Quantization: `INT8`
   - Batch Size: `16`

2. **Workload Parameters**
   - Requests/Second: `5`
   - Input Tokens: `512`
   - Output Tokens: `256`

3. **Deployment**
   - Scenario: `Development`
   - Pricing: `pay_as_you_go`

4. Click **"Calculate Sizing"**

**Expected Results:**
- GPU: NVIDIA L40S 48GB or A100 40GB
- GPU Count: 1-2 GPUs
- Monthly Cost: ~$2,500-$5,000

### Example 2: Production Setup
1. **Model Configuration**
   - Model Size: `Nemotron-70B`
   - Quantization: `FP16`
   - Batch Size: `32`

2. **Workload Parameters**
   - Requests/Second: `50`
   - Input Tokens: `1024`
   - Output Tokens: `512`

3. **Deployment**
   - Scenario: `Production`
   - Pricing: `reserved_1yr`

4. Click **"Calculate Sizing"**

**Expected Results:**
- GPU: NVIDIA A100 80GB or H100 80GB
- GPU Count: 4-8 GPUs
- Monthly Cost: ~$20,000-$40,000

## 🎯 Understanding Your Results

### Hardware Section
- **Recommended GPU**: Best GPU type for your needs
- **GPU Count**: Includes redundancy for availability
- **Total VRAM**: Available GPU memory
- **Storage**: Model and operational storage

### Performance Section
- **Throughput**: Tokens generated per second
- **Requests/Second**: How many requests you can handle
- **P99 Latency**: Response time for 99% of requests
- **Concurrent Requests**: Simultaneous request capacity

### Cost Section
- **Monthly/Annual**: Total deployment costs
- **Provider Comparison**: IBM watsonx.ai vs AWS vs Azure vs GCP
- **Cost per 1M Requests**: Unit economics

## 💡 Tips

1. **Start Small**: Begin with smaller models and scale up
2. **Use Quantization**: INT8 or INT4 can reduce costs by 50-75%
3. **Optimize Batch Size**: Larger batches improve efficiency
4. **Compare Providers**: Prices vary significantly
5. **Consider Reserved Pricing**: Save 30-50% with commitments

## 🔧 Troubleshooting

### App Won't Start
```bash
# Upgrade pip and reinstall
pip install --upgrade pip
pip install -r requirements.txt --upgrade
```

### Import Errors
```bash
# Make sure you're in the right directory
pwd  # Should show .../watsonx-nemotron-sizing

# Run from project root
streamlit run app.py
```

### Browser Doesn't Open
Manually navigate to: `http://localhost:8501`

## 📚 Next Steps

- Read the full [README.md](README.md) for detailed documentation
- Review [watsonx_nemotron_sizing_plan.md](../watsonx_nemotron_sizing_plan.md) for technical details
- Experiment with different configurations
- Export your results for documentation

## 🆘 Need Help?

1. Check the [README.md](README.md) troubleshooting section
2. Review example configurations above
3. Verify your Python version: `python --version` (need 3.9+)

---

**Ready to calculate?** Run `streamlit run app.py` and start sizing your deployment! 🚀
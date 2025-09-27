# AI-Driven Financial Market Surveillance of Shadow Insider Trading

This repository contains the implementation code for the paper "AI-Driven Financial Market Surveillance of Shadow Insider Trading" submitted to The British Accounting Review.

## Overview

This code implements AGMAN (Adaptive Graph Multi-Attention Network), a novel approach for detecting shadow insider trading patterns in financial markets. The model combines static relationship graphs (industry and corporate governance) with adaptive price-correlation graphs to identify suspicious trading activities.

## Architecture

- **Dual Graph Structure**: Physical graph (static) + Adaptive graph (dynamic)
- **Four-Branch Prediction**: Long/Short-term × Physical/Adaptive combinations  
- **Multi-Scale Attention Fusion**: Learnable combination of branch outputs
- **Dynamic Graph Updates**: Attention-based graph evolution during training

## Requirements

```
torch>=1.12.0
torch-geometric>=2.1.0
numpy>=1.21.0
pandas>=1.3.0
matplotlib>=3.5.0
scikit-learn>=1.0.0
```

Install dependencies:
```bash
pip install -r requirements.txt
```

## Data Format

### Sample Data Structure

1. **Stock Price Data** (`data/price_data/*.csv`):
```csv
Date,Close,High,Low,Open,Volume
2014-01-02,36.60,37.18,36.56,37.18,2678848
```

2. **Sector Relations** (`data/sector_relation.json`):
```json
{
  "Stock_A": "Biotechnology: Laboratory Analytical Instruments",
  "Stock_B": "Biotechnology: Laboratory Analytical Instruments"
}
```

3. **Wiki Relations** (`data/wiki_relation.json`):
```json
{
  "Stock_A": ["Stock_B", "instance-industry"]
}
```

## Usage

### Basic Training
```bash
python agman_main.py
```

## Note
The provided data is sample data for demonstration purposes. The actual implementation would require comprehensive financial datasets including stock prices, industry classifications, and corporate governance relationships.

## Citation

```bibtex
@article{li2025ai,
  title={AI-Driven Financial Market Surveillance of Shadow Insider Trading},
  author={Li, Boyu and Stenfors, Alexis and Hewage, Kaveesha and Guo, Ting and Mere, Peter and Chen, Fang},
  journal={The British Accounting Review},
  year={2025},
  note={Under review}
}
```

## License

This code is provided for research purposes only.
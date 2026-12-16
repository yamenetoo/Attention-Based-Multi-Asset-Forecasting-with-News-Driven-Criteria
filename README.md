# Attention-based multi-asset forecasting with news-driven criteria

Research prototype for combining financial news representations and temporal forecasting models.

## Current implementation

- [Data loader](src/data/loader.py)
- [FinBERT wrapper](src/models/finbert_wrapper.py)
- [Temporal Fusion Transformer module](src/models/tft.py)
- [Attention utilities](src/models/attention_utils.py)
- [Default configuration](src/config/default.yaml)
- [Environment](environment.yml) and [dependencies](requirements.txt)

## Setup for development

```bash
git clone https://github.com/yamenetoo/Attention-Based-Multi-Asset-Forecasting-with-News-Driven-Criteria.git
cd Attention-Based-Multi-Asset-Forecasting-with-News-Driven-Criteria
python -m venv venv
# Linux/macOS:
source venv/bin/activate
# Windows PowerShell (instead): .\venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

The FinBERT wrapper loads pretrained model resources through Transformers. Network access and compatible dependencies may be needed.

## Status and limitations

This checkout does not contain a complete training, evaluation, backtesting or criteria-extraction pipeline, the manuscript, or datasets. The earlier README described a broader planned architecture; it remains available in Git history. No reproducible end-to-end forecasting or trading performance is claimed. Attention weights alone do not establish causal effects. Validate chronological splits, leakage controls and transaction costs before interpreting any future experiments.

See [LICENSE](LICENSE).

## Related methodology

- [medsent](https://github.com/yamenetoo/medsent) — Text sentiment analysis research components.
- [Artificial-Neural-Network-Analysis-Using-Statistical-Approaches](https://github.com/yamenetoo/Artificial-Neural-Network-Analysis-Using-Statistical-Approaches) — Statistical neural network analysis.

If this research is useful to you, consider starring the repository to bookmark it. Feedback and reproducible issue reports are welcome.

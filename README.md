# AI Stock Assistant

A simple command-line stock analysis tool that integrates:

- Technical indicators (MA, RSI, MACD, OBV, volatility)
- News sentiment using FinBERT
- Basic fundamentals and valuation
- Candle pattern scoring
- Risk rating and investment suggestions
- Automatic chart generation (PNG)

This project is for research and demonstration purposes only. It does not provide financial advice.

## How to Run

(Optional) create a virtual environment:

```bash
python -m venv venv
venv\Scripts\activate         # Windows
# source venv/bin/activate    # macOS/Linux
```

Install required libraries:

```bash
pip install -r requirements.txt
```

Run the analysis:

```bash
python ai_stock_assistant.py TSLA
```

You may replace TSLA with any other ticker symbol, such as AAPL, NVDA, MSFT, etc.

## Output

- Price, moving averages, RSI, volatility, volume ratio
- Technical, sentiment, fundamental, candle and risk scores
- Investment suggestion
- News summary
- One PNG chart saved locally

## Disclaimer

This tool is for educational use only. It does not constitute investment advice.

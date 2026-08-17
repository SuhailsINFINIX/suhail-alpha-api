from fastapi import FastAPI, HTTPException
import yfinance as yf
import pandas as pd
import numpy as np

app = FastAPI(
    title="Suhail Quantitative Alpha Engine",
    version="3.0",
    description="Institutional-grade multi-factor scoring and signal classification API for quantitative developers."
)

def calculate_rsi(series: pd.Series, period: int = 14) -> float:
    """Calculates standard Relative Strength Index (RSI)."""
    delta = series.diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
    rs = gain / loss
    rsi = 100 - (100 / (1 + rs))
    return float(rsi.iloc[-1]) if not rsi.empty and not np.isnan(rsi.iloc[-1]) else 50.0

@app.get("/")
def home():
    return {"status": "online", "engine": "Suhail Quantitative Alpha Pipeline v3.0"}

@app.get("/quant/alpha/{ticker}")
def get_quantitative_alpha(ticker: str):
    """
    Executes a multi-factor quantitative scoring pipeline:
    - Normalizes intraday price deviations.
    - Computes RSI momentum and Volume Z-Score.
    - Outputs a composite Alpha Score (-100 to +100) and market regime classification.
    """
    try:
        clean_ticker = ticker.upper().strip()
        
        # Pull 1 day of 5-minute interval data
        stock = yf.Ticker(clean_ticker)
        df = stock.history(period="1d", interval="5m")
        
        if df.empty or len(df) < 15:
            raise HTTPException(status_code=404, detail=f"Insufficient tick data for quantitative model on '{clean_ticker}'.")
        
        closes = df['Close']
        volumes = df['Volume']
        
        # --- STEP 1: INDICATOR CALCULATIONS ---
        current_price = float(closes.iloc[-1])
        sma_20 = float(closes.rolling(window=min(20, len(closes))).mean().iloc[-1])
        
        # Price Deviation Normalization (Z-score proxy relative to moving average)
        price_std = float(closes.std())
        price_zscore = (current_price - sma_20) / price_std if price_std > 0 else 0.0
        
        # Momentum Indicator (RSI)
        rsi_val = calculate_rsi(closes, period=min(14, len(closes) - 1))
        
        # Volume Flow Normalization (Z-score of volume surge)
        vol_mean = float(volumes.mean())
        vol_std = float(volumes.std())
        volume_zscore = (float(volumes.iloc[-1]) - vol_mean) / vol_std if vol_std > 0 else 0.0

        # --- STEP 2: WEIGHTED SCORING MODEL ---
        # Weights assigned to factors: Price Trend (40%), Momentum/RSI (30%), Volume Anomaly (30%)
        # Normalizing components into a unified scale
        trend_score = np.clip(price_zscore * 33.3, -50, 50)
        
        # RSI mapping: 50 is neutral, >50 bullish, <50 bearish
        momentum_score = (rsi_val - 50) * 2  # Scales 0-100 RSI to -100 to +100 range, clamped later
        
        # Volume anomaly score
        volume_score = np.clip(volume_zscore * 25, -25, 25)
        
        # Composite Alpha Score calculation (-100 to +100 bounds)
        composite_alpha = round(float((trend_score * 0.4) + (momentum_score * 0.3) + (volume_score * 0.3)), 2)
        composite_alpha = np.clip(composite_alpha, -100.0, 100.0)

        # --- STEP 3: REGIME & SIGNAL CLASSIFICATION ---
        if composite_alpha >= 40.0:
            regime = "STRONG_ACCUMULATION"
            actionable_bias = "LONG_BIAS"
        elif composite_alpha <= -40.0:
            regime = "HEAVY_DISTRIBUTION"
            actionable_bias = "SHORT_BIAS"
        else:
            regime = "NEUTRAL_CHOP"
            actionable_bias = "MEAN_REVERSION"

        info = stock.info
        
        return {
            "status": "success",
            "symbol": clean_ticker,
            "asset_name": info.get('longName', clean_ticker),
            "methodology_version": "v3.0-multi-factor",
            "metrics": {
                "current_price": current_price,
                "sma_20": round(sma_20, 2),
                "rsi_14": round(rsi_val, 2),
                "price_zscore": round(price_zscore, 3),
                "volume_zscore": round(volume_zscore, 3)
            },
            "alpha_model": {
                "composite_score": composite_alpha,
                "market_regime": regime,
                "execution_bias": actionable_bias
            }
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
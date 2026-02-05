import streamlit as st
import yfinance as yf
import pandas as pd
import pandas_ta as ta
import plotly.graph_objects as go
import matplotlib.pyplot as plt
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from textblob import TextBlob
import requests
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

st.set_page_config(
    page_title="Advanced Stock Analysis Platform",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

def get_trading_signals(df):
    """
    Calculate trading signals using multiple indicators: EMA crossover, MACD, Bollinger Bands, and ATR-based stop loss/target.
    """
    # 1. Calculate Indicators (only if sufficient data)
    n = len(df)
    if n >= 9:
        df.ta.ema(length=9, append=True)
    if n >= 21:
        df.ta.ema(length=21, append=True)
    if n >= 50:
        df.ta.ema(length=50, append=True)
    if n >= 200:
        df.ta.ema(length=200, append=True)
    if n >= 26:
        df.ta.macd(fast=12, slow=26, signal=9, append=True)
    if n >= 20:
        df.ta.bbands(length=20, std=2, append=True)
    if n >= 14:
        df.ta.atr(length=14, append=True)  # Used for Stop Loss
        df.ta.rsi(length=14, append=True)

    # 2. Entry Logic: Combine EMA Crossover and MACD (only if available)
    entry_signals = []
    if 'EMA_9' in df.columns and 'EMA_21' in df.columns:
        ema_entry = (df['EMA_9'] > df['EMA_21']) & (df['EMA_9'].shift(1) <= df['EMA_21'].shift(1))
        entry_signals.append(ema_entry)
    if 'MACD_12_26_9' in df.columns and 'MACDs_12_26_9' in df.columns:
        macd_entry = (df['MACD_12_26_9'] > df['MACDs_12_26_9']) & (df['MACD_12_26_9'].shift(1) <= df['MACDs_12_26_9'].shift(1))
        entry_signals.append(macd_entry)

    if entry_signals:
        df['Entry_Signal'] = pd.concat(entry_signals, axis=1).any(axis=1)
    else:
        df['Entry_Signal'] = False

    # Exit Logic: Opposite conditions
    exit_signals = []
    if 'EMA_9' in df.columns and 'EMA_21' in df.columns:
        ema_exit = (df['EMA_9'] < df['EMA_21']) & (df['EMA_9'].shift(1) >= df['EMA_21'].shift(1))
        exit_signals.append(ema_exit)
    if 'MACD_12_26_9' in df.columns and 'MACDs_12_26_9' in df.columns:
        macd_exit = (df['MACD_12_26_9'] < df['MACDs_12_26_9']) & (df['MACD_12_26_9'].shift(1) >= df['MACDs_12_26_9'].shift(1))
        exit_signals.append(macd_exit)

    if exit_signals:
        df['Exit_Signal'] = pd.concat(exit_signals, axis=1).any(axis=1)
    else:
        df['Exit_Signal'] = False

    # 3. Dynamic Stop Loss (Current Price - 2x ATR)
    df['Stop_Loss'] = df['Close'] - (df['ATRr_14'] * 2)
    # 4. Target (Current Price + 3x ATR for 1.5 Risk/Reward)
    df['Target'] = df['Close'] + (df['ATRr_14'] * 3)

    return df

def fetch_stock_data(ticker, period="6mo"):
    """
    Fetch stock data from Yahoo Finance.
    """
    try:
        stock = yf.Ticker(ticker)
        data = stock.history(period=period)
        if data.empty:
            st.error("Stock not found. Please check the ticker symbol.")
            return None
        return data
    except Exception as e:
        st.error(f"Error fetching data: {str(e)}")
        return None

def analyze_stock(ticker_symbol, period="1y", show_chart=True):
    """
    Analyzes a stock for short-term and long-term trends.

    Parameters:
    - ticker_symbol: Stock ticker (e.g., 'AAPL', 'RELIANCE.NS')
    - period: Data period (e.g., '1y', '6mo')
    - show_chart: Whether to display the chart

    Returns:
    - dict: Analysis results
    """
    try:
        # 1. Fetch Data
        stock = yf.Ticker(ticker_symbol)
        hist = stock.history(period=period)
        info = stock.info

        if hist.empty:
            return {"error": "Stock not found. Please check the ticker."}

        # 2. Technical Analysis (Short Term)
        hist['MA20'] = hist['Close'].rolling(window=20).mean()
        hist['MA50'] = hist['Close'].rolling(window=50).mean()

        # Improved RSI Calculation using pandas_ta
        hist.ta.rsi(length=14, append=True)

        current_price = hist['Close'].iloc[-1]
        ma20 = hist['MA20'].iloc[-1]
        ma50 = hist['MA50'].iloc[-1]
        rsi = hist['RSI_14'].iloc[-1]

        # 3. Fundamental Analysis (Long Term)
        pe_ratio = info.get('trailingPE', 'N/A')
        pb_ratio = info.get('priceToBook', 'N/A')
        debt_to_equity = info.get('debtToEquity', 'N/A')
        market_cap = info.get('marketCap', 'N/A')
        eps = info.get('trailingEps', 'N/A')
        dividend_yield = info.get('dividendYield', 'N/A')

        # Risk Metrics
        returns = hist['Close'].pct_change().dropna()
        volatility = returns.std() * (252 ** 0.5)  # Annualized volatility
        risk_free_rate = 0.02  # Assume 2% risk-free rate
        sharpe_ratio = (returns.mean() * 252 - risk_free_rate) / volatility if volatility > 0 else 'N/A'

        # Beta calculation (simplified, using S&P 500 as market)
        try:
            market_data = yf.Ticker('^GSPC').history(period=period)['Close'].pct_change().dropna()
            stock_returns = hist['Close'].pct_change().dropna()
            common_dates = stock_returns.index.intersection(market_data.index)
            if len(common_dates) > 10:
                beta = stock_returns.loc[common_dates].cov(market_data.loc[common_dates]) / market_data.loc[common_dates].var()
            else:
                beta = 'N/A'
        except:
            beta = 'N/A'

        # 4. Generating the Feedback Logic
        analysis = {
            "ticker": ticker_symbol,
            "company_name": info.get('longName', ticker_symbol),
            "current_price": current_price,
            "short_term": {},
            "long_term": {},
            "fundamentals": {
                "pe_ratio": pe_ratio,
                "pb_ratio": pb_ratio,
                "debt_to_equity": debt_to_equity,
                "market_cap": market_cap,
                "eps": eps,
                "dividend_yield": dividend_yield,
                "volatility": volatility,
                "sharpe_ratio": sharpe_ratio,
                "beta": beta
            }
        }

        # --- SHORT TERM FEEDBACK ---
        if current_price > ma20 and rsi < 70:
            st_advice = "✅ POSITIVE: Price is above 20-day average with room to grow."
            st_signal = "BUY"
        elif rsi > 70:
            st_advice = "⚠️ CAUTION: Stock is Overbought (RSI > 70). Expect a dip."
            st_signal = "SELL"
        else:
            st_advice = "❌ NEGATIVE: Short-term trend is downward."
            st_signal = "HOLD"

        analysis["short_term"] = {
            "advice": st_advice,
            "signal": st_signal,
            "rsi": rsi,
            "ma20": ma20
        }

        # --- LONG TERM FEEDBACK ---
        lt_score = 0
        lt_reasons = []

        if isinstance(pe_ratio, (int, float)) and pe_ratio < 25:
            lt_score += 1
            lt_reasons.append("Reasonable P/E ratio")
        elif isinstance(pe_ratio, (int, float)) and pe_ratio > 40:
            lt_score -= 1
            lt_reasons.append("High P/E ratio")

        if isinstance(pb_ratio, (int, float)) and pb_ratio < 3:
            lt_score += 1
            lt_reasons.append("Reasonable P/B ratio")

        if isinstance(debt_to_equity, (int, float)) and debt_to_equity < 1:
            lt_score += 1
            lt_reasons.append("Low debt-to-equity")

        if isinstance(dividend_yield, (int, float)) and dividend_yield > 0.02:
            lt_score += 1
            lt_reasons.append("Good dividend yield")

        if isinstance(sharpe_ratio, (int, float)) and sharpe_ratio > 1:
            lt_score += 1
            lt_reasons.append("Positive Sharpe ratio")

        if lt_score >= 3:
            lt_advice = f"✅ STRONG BUY: {', '.join(lt_reasons)}"
            lt_signal = "BUY"
        elif lt_score >= 1:
            lt_advice = f"✅ BUY: {', '.join(lt_reasons)}"
            lt_signal = "BUY"
        elif lt_score == 0:
            lt_advice = "⚠️ HOLD: Mixed signals"
            lt_signal = "HOLD"
        else:
            lt_advice = f"❌ SELL: {', '.join(lt_reasons)}"
            lt_signal = "SELL"

        analysis["long_term"] = {
            "advice": lt_advice,
            "signal": lt_signal,
            "pe_ratio": pe_ratio,
            "score": lt_score
        }

        # 5. Visual Chart
        if show_chart:
            plt.figure(figsize=(12, 6))
            plt.plot(hist['Close'], label='Price', color='black', alpha=0.6)
            plt.plot(hist['MA20'], label='20-Day MA (Short Term)', color='blue')
            plt.plot(hist['MA50'], label='50-Day MA (Long Term)', color='red')
            plt.title(f"{ticker_symbol} Trend Analysis")
            plt.legend()
            plt.grid(True)
            plt.show()

        return analysis

    except Exception as e:
        return {"error": f"Error analyzing stock: {str(e)}"}

def backtest_signals(df, initial_capital=10000):
    """
    Backtest trading signals and calculate performance metrics.
    """
    df = df.copy()
    df = get_trading_signals(df)

    # Initialize variables
    capital = initial_capital
    position = 0  # 0: no position, 1: long
    trades = []
    entry_price = 0

    for i, row in df.iterrows():
        if position == 0 and row['Entry_Signal']:
            # Enter long position
            position = 1
            entry_price = row['Close']
            entry_date = i
        elif position == 1 and row['Exit_Signal']:
            # Exit position
            exit_price = row['Close']
            pnl = (exit_price - entry_price) / entry_price
            capital *= (1 + pnl)
            trades.append({
                'entry_date': entry_date,
                'exit_date': i,
                'entry_price': entry_price,
                'exit_price': exit_price,
                'pnl': pnl
            })
            position = 0

    # Calculate metrics
    if trades:
        returns = [t['pnl'] for t in trades]
        win_rate = sum(1 for r in returns if r > 0) / len(returns)
        total_return = (capital - initial_capital) / initial_capital
        max_drawdown = min(returns) if returns else 0
        sharpe_ratio = np.mean(returns) / np.std(returns) if np.std(returns) > 0 else 0
    else:
        win_rate = 0
        total_return = 0
        max_drawdown = 0
        sharpe_ratio = 0

    return {
        'total_return': total_return,
        'win_rate': win_rate,
        'max_drawdown': max_drawdown,
        'sharpe_ratio': sharpe_ratio,
        'num_trades': len(trades),
        'final_capital': capital
    }

def build_lstm_model(data, time_step=60):
    """
    Build and train LSTM model for price prediction.
    """
    # Prepare data
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaled_data = scaler.fit_transform(data['Close'].values.reshape(-1, 1))

    x_train, y_train = [], []
    for i in range(time_step, len(scaled_data)):
        x_train.append(scaled_data[i-time_step:i, 0])
        y_train.append(scaled_data[i, 0])

    x_train, y_train = np.array(x_train), np.array(y_train)
    x_train = np.reshape(x_train, (x_train.shape[0], x_train.shape[1], 1))

    # Build model
    model = Sequential()
    model.add(LSTM(units=50, return_sequences=True, input_shape=(x_train.shape[1], 1)))
    model.add(Dropout(0.2))
    model.add(LSTM(units=50, return_sequences=False))
    model.add(Dropout(0.2))
    model.add(Dense(units=1))

    model.compile(optimizer='adam', loss='mean_squared_error')
    model.fit(x_train, y_train, epochs=10, batch_size=32, verbose=0)

    # Predict next 30 days
    last_60_days = scaled_data[-time_step:]
    x_test = np.array([last_60_days])
    x_test = np.reshape(x_test, (x_test.shape[0], x_test.shape[1], 1))

    predictions = []
    for _ in range(30):
        pred = model.predict(x_test, verbose=0)
        predictions.append(pred[0][0])
        x_test = np.append(x_test[:, 1:, :], pred.reshape(1, 1, 1), axis=1)

    predictions = scaler.inverse_transform(np.array(predictions).reshape(-1, 1)).flatten()

    return predictions, scaler

def get_sentiment_score(ticker):
    """
    Fetch recent news and calculate sentiment score.
    """
    try:
        # Get news from yfinance
        stock = yf.Ticker(ticker)
        news = stock.news[:10]  # Last 10 news items

        if not news:
            return 0

        sentiments = []
        for item in news:
            title = item.get('title', '')
            if title:
                blob = TextBlob(title)
                sentiments.append(blob.sentiment.polarity)

        return np.mean(sentiments) if sentiments else 0
    except:
        return 0

def simulate_portfolio(tickers, weights, period="1y"):
    """
    Simulate portfolio performance.
    """
    try:
        portfolio_data = pd.DataFrame()
        for ticker in tickers:
            data = fetch_stock_data(ticker, period)
            if data is not None:
                portfolio_data[ticker] = data['Close']

        # Calculate portfolio returns
        portfolio_returns = portfolio_data.pct_change().dropna()
        portfolio_weights = np.array(weights) / np.sum(weights)
        portfolio_returns['Portfolio'] = portfolio_returns.dot(portfolio_weights)

        # Benchmark (S&P 500)
        benchmark = fetch_stock_data('^GSPC', period)
        if benchmark is not None:
            benchmark_returns = benchmark['Close'].pct_change().dropna()
            portfolio_returns['Benchmark'] = benchmark_returns

        # Cumulative returns
        cumulative_returns = (1 + portfolio_returns).cumprod() - 1

        return cumulative_returns
    except:
        return None

# --- STREAMLIT APP ---
# Custom CSS for professional styling
st.markdown("""
<style>
    .main-header {
        text-align: center;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 3rem;
        font-weight: bold;
        margin-bottom: 0.5rem;
    }
    .sub-header {
        text-align: center;
        color: #666;
        font-size: 1.2rem;
        margin-bottom: 2rem;
    }
    .metric-card {
        background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%);
        border-radius: 10px;
        padding: 20px;
        margin: 10px 0;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
    }
    .sidebar-content {
        background: #f8f9fa;
        padding: 20px;
        border-radius: 10px;
        margin: 10px 0;
    }
    .tab-content {
        background: white;
        padding: 20px;
        border-radius: 10px;
        box-shadow: 0 2px 4px rgba(0, 0, 0, 0.1);
        margin: 10px 0;
    }
</style>
""", unsafe_allow_html=True)

# Professional Header
st.markdown('<h1 class="main-header">🚀 Advanced Stock Analysis Platform</h1>', unsafe_allow_html=True)
st.markdown('<p class="sub-header">Professional Trading Signals & Market Intelligence</p>', unsafe_allow_html=True)

st.markdown("---")

# Sidebar for inputs
with st.sidebar:
    st.header("📊 Analysis Configuration")
    st.markdown("### Stock Selection")
    ticker = st.text_input("Enter Stock Ticker (e.g., AAPL, RELIANCE.NS)", "AAPL", key="ticker_input").upper()
    period = st.selectbox("Select Time Period", ["1mo", "3mo", "6mo", "1y", "2y"], index=2, key="period_select")

    st.markdown("---")
    run_analysis = st.button("🚀 Analyze Stock", type="primary", use_container_width=True)

    if run_analysis:
        st.success("Analysis initiated! Processing data...")

    st.markdown("---")
    st.markdown("### 📈 Platform Features")
    st.markdown("- **Trading Signals**: Technical entry/exit points")
    st.markdown("- **Trend Analysis**: Short & long-term outlook")
    st.markdown("- **Fundamentals**: Valuation & financial health")
    st.markdown("- **Advanced Charts**: EMAs, MACD, RSI, Bollinger Bands")
    st.markdown("- **Backtesting**: Historical performance simulation")
    st.markdown("- **ML Predictions**: LSTM price forecasting")
    st.markdown("- **Sentiment Analysis**: News-based market sentiment")
    st.markdown("- **Portfolio Simulation**: Multi-asset performance")

if run_analysis:
    with st.spinner("Fetching data and analyzing..."):
        data = fetch_stock_data(ticker, period)
        if data is not None:
            # Apply trading signals
            data = get_trading_signals(data)
            latest = data.iloc[-1]

            # Tabs for different views
            tab1, tab2, tab3, tab4, tab5, tab6, tab7, tab8 = st.tabs(["Trading Signals", "Trend Analysis", "Fundamentals", "Advanced Charts", "Backtesting", "ML Predictions", "Sentiment Analysis", "Portfolio Simulation"])

            with tab1:
                st.subheader(f"Trading Signals for {ticker}")

                # Candlestick Chart
                fig = go.Figure(data=[go.Candlestick(x=data.index, open=data['Open'], high=data['High'],
                                                     low=data['Low'], close=data['Close'], name='Price')])

                # Add BUY Signals (Green Upward Arrows)
                buy_signals = data[data['Entry_Signal']]
                if not buy_signals.empty:
                    fig.add_trace(go.Scatter(x=buy_signals.index, y=buy_signals['Low'] * 0.98,
                                             mode='markers', marker=dict(symbol='triangle-up', size=12, color='lime'),
                                             name='BUY Entry'))

                # Add SELL Signals (Red Downward Arrows)
                sell_signals = data[data['Exit_Signal']]
                if not sell_signals.empty:
                    fig.add_trace(go.Scatter(x=sell_signals.index, y=sell_signals['High'] * 1.02,
                                             mode='markers', marker=dict(symbol='triangle-down', size=12, color='red'),
                                             name='SELL Exit'))

                # Add Target & Stop Loss Lines for the CURRENT price (only if ATR exists)
                if 'ATRr_14' in data.columns:
                    fig.add_hline(y=latest['Target'], line_dash="dash", line_color="green", annotation_text="Target")
                    fig.add_hline(y=latest['Stop_Loss'], line_dash="dash", line_color="red", annotation_text="Stop Loss")

                fig.update_layout(template="plotly_dark", height=600, xaxis_rangeslider_visible=False)
                st.plotly_chart(fig, use_container_width=True)

                # Trade Summary with Professional Cards
                st.subheader("💼 Current Trade Setup")
                st.markdown('<div class="metric-card">', unsafe_allow_html=True)
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("📈 Recommended Entry", f"${latest['Close']:.2f}", delta="Current Price")
                with col2:
                    if 'ATRr_14' in data.columns:
                        st.metric("🎯 Take Profit", f"${latest['Target']:.2f}", delta=f"+{((latest['Target']-latest['Close'])/latest['Close']*100):.1f}%")
                    else:
                        st.metric("🎯 Take Profit", "N/A")
                with col3:
                    if 'ATRr_14' in data.columns:
                        st.metric("🛡️ Stop Loss", f"${latest['Stop_Loss']:.2f}", delta=f"{((latest['Stop_Loss']-latest['Close'])/latest['Close']*100):.1f}%")
                    else:
                        st.metric("🛡️ Stop Loss", "N/A")
                st.markdown('</div>', unsafe_allow_html=True)

            with tab2:
                st.subheader(f"Trend Analysis for {ticker}")
                # Use the improved trend_bot function
                analysis = analyze_stock(ticker, period=period, show_chart=False)
                if "error" in analysis:
                    st.error(analysis["error"])
                else:
                    st.write(f"**Company:** {analysis['company_name']}")
                    st.write(f"**Current Price:** ${analysis['current_price']:.2f}")

                    st.markdown("### Short-Term Outlook")
                    st.write(f"**Signal:** {analysis['short_term']['signal']}")
                    st.write(analysis['short_term']['advice'])
                    st.write(f"**RSI:** {analysis['short_term']['rsi']:.2f}")

                    st.markdown("### Long-Term Outlook")
                    st.write(f"**Signal:** {analysis['long_term']['signal']}")
                    st.write(analysis['long_term']['advice'])
                    st.write(f"**P/E Ratio:** {analysis['long_term']['pe_ratio']}")

            with tab3:
                st.subheader(f"Fundamentals for {ticker}")
                analysis = analyze_stock(ticker, period=period, show_chart=False)
                if "error" not in analysis:
                    col1, col2 = st.columns(2)
                    with col1:
                        st.markdown("### Valuation Metrics")
                        st.write(f"**P/E Ratio:** {analysis['fundamentals']['pe_ratio']}")
                        st.write(f"**P/B Ratio:** {analysis['fundamentals']['pb_ratio']}")
                        st.write(f"**EPS:** {analysis['fundamentals']['eps']}")
                        st.write(f"**Dividend Yield:** {analysis['fundamentals']['dividend_yield']}")

                    with col2:
                        st.markdown("### Financial Health")
                        st.write(f"**Debt-to-Equity:** {analysis['fundamentals']['debt_to_equity']}")
                        st.write(f"**Market Cap:** {analysis['fundamentals']['market_cap']}")

                        st.markdown("### Risk Metrics")
                        st.write(f"**Volatility:** {analysis['fundamentals']['volatility']:.2%}")
                        st.write(f"**Sharpe Ratio:** {analysis['fundamentals']['sharpe_ratio']}")
                        st.write(f"**Beta:** {analysis['fundamentals']['beta']}")
                else:
                    st.error(analysis["error"])

            with tab4:
                st.subheader(f"Advanced Charts for {ticker}")

                # Price with EMAs
                fig = go.Figure()
                fig.add_trace(go.Candlestick(x=data.index, open=data['Open'], high=data['High'],
                                             low=data['Low'], close=data['Close'], name='Price'))

                # Add EMAs (only if they exist)
                if 'EMA_9' in data.columns:
                    fig.add_trace(go.Scatter(x=data.index, y=data['EMA_9'], line=dict(color='blue', width=1), name='EMA 9'))
                if 'EMA_21' in data.columns:
                    fig.add_trace(go.Scatter(x=data.index, y=data['EMA_21'], line=dict(color='orange', width=1), name='EMA 21'))
                if 'EMA_50' in data.columns:
                    fig.add_trace(go.Scatter(x=data.index, y=data['EMA_50'], line=dict(color='green', width=1), name='EMA 50'))
                if 'EMA_200' in data.columns:
                    fig.add_trace(go.Scatter(x=data.index, y=data['EMA_200'], line=dict(color='red', width=1), name='EMA 200'))

                # Add Bollinger Bands (only if they exist)
                if 'BBU_20_2.0' in data.columns:
                    fig.add_trace(go.Scatter(x=data.index, y=data['BBU_20_2.0'], line=dict(color='gray', width=1, dash='dash'), name='Upper BB'))
                if 'BBL_20_2.0' in data.columns:
                    fig.add_trace(go.Scatter(x=data.index, y=data['BBL_20_2.0'], line=dict(color='gray', width=1, dash='dash'), name='Lower BB'))

                fig.update_layout(template="plotly_dark", height=400, xaxis_rangeslider_visible=False, title="Price with EMAs and Bollinger Bands")
                st.plotly_chart(fig, use_container_width=True)

                # MACD Chart
                fig_macd = go.Figure()
                fig_macd.add_trace(go.Scatter(x=data.index, y=data['MACD_12_26_9'], line=dict(color='blue'),
                                              name='MACD'))
                fig_macd.add_trace(go.Scatter(x=data.index, y=data['MACDs_12_26_9'], line=dict(color='red'),
                                              name='Signal'))
                fig_macd.add_trace(go.Bar(x=data.index, y=data['MACDh_12_26_9'], name='Histogram',
                                          marker_color='green'))
                fig_macd.update_layout(template="plotly_dark", height=300, title="MACD Indicator")
                st.plotly_chart(fig_macd, use_container_width=True)

                # RSI Chart
                fig_rsi = go.Figure()
                fig_rsi.add_trace(go.Scatter(x=data.index, y=data['RSI_14'], line=dict(color='purple'),
                                             name='RSI'))
                fig_rsi.add_hline(y=70, line_dash="dash", line_color="red", annotation_text="Overbought")
                fig_rsi.add_hline(y=30, line_dash="dash", line_color="green", annotation_text="Oversold")
                fig_rsi.update_layout(template="plotly_dark", height=250, title="RSI Indicator",
                                      yaxis_range=[0, 100])
                st.plotly_chart(fig_rsi, use_container_width=True)

                # Volume Chart
                fig_vol = go.Figure()
                fig_vol.add_trace(go.Bar(x=data.index, y=data['Volume'], name='Volume',
                                         marker_color='lightblue'))
                fig_vol.update_layout(template="plotly_dark", height=250, title="Volume")
                st.plotly_chart(fig_vol, use_container_width=True)

            with tab5:
                st.subheader(f"Backtesting Results for {ticker}")
                backtest_results = backtest_signals(data)

                col1, col2, col3, col4 = st.columns(4)
                col1.metric("Total Return", f"{backtest_results['total_return']:.2%}")
                col2.metric("Win Rate", f"{backtest_results['win_rate']:.2%}")
                col3.metric("Number of Trades", backtest_results['num_trades'])
                col4.metric("Final Capital", f"${backtest_results['final_capital']:.2f}")

                st.markdown("### Performance Metrics")
                st.write(f"**Sharpe Ratio:** {backtest_results['sharpe_ratio']:.2f}")
                st.write(f"**Max Drawdown:** {backtest_results['max_drawdown']:.2%}")

                # Plot equity curve
                fig = go.Figure()
                fig.add_trace(go.Scatter(x=data.index, y=data['Close'], mode='lines', name='Stock Price'))
                fig.update_layout(template="plotly_dark", title="Stock Price vs Time")
                st.plotly_chart(fig, use_container_width=True)

            with tab6:
                st.subheader(f"Machine Learning Predictions for {ticker}")
                if len(data) >= 60:
                    with st.spinner("Training LSTM model..."):
                        predictions, scaler = build_lstm_model(data)

                    # Create future dates
                    last_date = data.index[-1]
                    future_dates = [last_date + timedelta(days=i) for i in range(1, 31)]

                    fig = go.Figure()
                    fig.add_trace(go.Scatter(x=data.index[-60:], y=data['Close'].iloc[-60:], mode='lines', name='Historical'))
                    fig.add_trace(go.Scatter(x=future_dates, y=predictions, mode='lines', name='Predictions', line=dict(dash='dash')))
                    fig.update_layout(template="plotly_dark", title="LSTM Price Predictions (Next 30 Days)")
                    st.plotly_chart(fig, use_container_width=True)

                    st.info("Note: These are machine learning predictions and should not be used as sole investment advice.")
                else:
                    st.warning("Not enough data for ML predictions. Need at least 60 data points.")

            with tab7:
                st.subheader(f"Sentiment Analysis for {ticker}")
                sentiment = get_sentiment_score(ticker)
                st.metric("Sentiment Score", f"{sentiment:.2f}")

                if sentiment > 0.1:
                    st.success("🟢 Positive sentiment detected in recent news")
                elif sentiment < -0.1:
                    st.error("🔴 Negative sentiment detected in recent news")
                else:
                    st.info("🟡 Neutral sentiment in recent news")

                # Display recent news
                try:
                    stock = yf.Ticker(ticker)
                    news = stock.news[:5]
                    if news:
                        st.markdown("### Recent News Headlines")
                        for item in news:
                            st.write(f"- {item.get('title', 'No title')}")
                except:
                    st.write("Unable to fetch news at this time.")

            with tab8:
                st.subheader("Portfolio Simulation")
                st.markdown("Enter multiple tickers and weights to simulate portfolio performance.")

                portfolio_input = st.text_area("Enter tickers and weights (e.g., AAPL:0.3, MSFT:0.4, GOOGL:0.3)", "AAPL:0.5, MSFT:0.3, GOOGL:0.2")
                portfolio_period = st.selectbox("Portfolio Period", ["6mo", "1y", "2y"], index=1)

                if st.button("Simulate Portfolio"):
                    try:
                        # Parse input
                        pairs = [pair.strip() for pair in portfolio_input.split(',')]
                        tickers = []
                        weights = []

                        for pair in pairs:
                            if ':' in pair:
                                ticker, weight = pair.split(':')
                                tickers.append(ticker.strip().upper())
                                weights.append(float(weight.strip()))

                        if len(tickers) > 0 and len(weights) == len(tickers):
                            with st.spinner("Simulating portfolio..."):
                                cumulative_returns = simulate_portfolio(tickers, weights, portfolio_period)

                            if cumulative_returns is not None:
                                fig = go.Figure()
                                for col in cumulative_returns.columns:
                                    fig.add_trace(go.Scatter(x=cumulative_returns.index, y=cumulative_returns[col],
                                                           mode='lines', name=col))
                                fig.update_layout(template="plotly_dark", title="Portfolio Performance vs Benchmark")
                                st.plotly_chart(fig, use_container_width=True)

                                # Performance metrics
                                final_returns = cumulative_returns.iloc[-1]
                                st.markdown("### Final Returns")
                                for asset, ret in final_returns.items():
                                    st.write(f"**{asset}:** {ret:.2%}")
                            else:
                                st.error("Unable to simulate portfolio. Check tickers and try again.")
                        else:
                            st.error("Invalid input format. Use: TICKER:WEIGHT, TICKER:WEIGHT")
                    except Exception as e:
                        st.error(f"Error simulating portfolio: {str(e)}")

st.sidebar.markdown("---")
st.sidebar.markdown("### 🚀 Quick Start Guide")
st.sidebar.markdown("1. **Enter Ticker**: Input stock symbol (e.g., AAPL)")
st.sidebar.markdown("2. **Select Period**: Choose analysis timeframe")
st.sidebar.markdown("3. **Analyze**: Click to process data")
st.sidebar.markdown("4. **Explore**: Navigate through 8 analysis tabs")

st.sidebar.markdown("---")
st.sidebar.markdown("### 💡 Pro Tips")
st.sidebar.markdown("- Use longer periods for better ML predictions")
st.sidebar.markdown("- Check sentiment for market psychology")
st.sidebar.markdown("- Backtest signals before trading")
st.sidebar.markdown("- Diversify with portfolio simulation")

# Professional Footer
st.markdown("---")
col1, col2, col3 = st.columns([1, 2, 1])
with col2:
    st.markdown("""
    <div style='text-align: center; color: #666; padding: 20px;'>
        <p><strong>Advanced Stock Analysis Platform</strong></p>
        <p>Built with ❤️ using Streamlit, yFinance, TensorFlow & Plotly</p>
        <p style='font-size: 0.8em;'>⚠️ This tool is for educational purposes only. Not financial advice.</p>
    </div>
    """, unsafe_allow_html=True)

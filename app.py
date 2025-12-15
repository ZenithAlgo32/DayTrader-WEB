# app.py  —— 直接保存为这个文件名

import streamlit as st
import akshare as ak
import mplfinance as mpf
import pandas as pd
import requests
import json
import time
import os
from datetime import datetime

# ==================== 配置 ====================
st.set_page_config(page_title="AI期货价格行为学分析系统", layout="wide")
st.title("🚀 AI期货价格行为学分析系统")
st.markdown("**基于真实数据 + Qwen2:7B大模型的专业Price Action分析**")

# 侧边栏参数选择
st.sidebar.header("参数设置")
SYMBOL = st.sidebar.text_input("期货合约代码", value="V2601", help="如 V2601, RB2505, AU2512, P2605")
period_options = {"1分钟": "1", "5分钟": "5", "15分钟": "15", "30分钟": "30", "60分钟": "60"}
PERIOD_NAME = st.sidebar.selectbox("K线周期", options=list(period_options.keys()), index=1)
PERIOD = period_options[PERIOD_NAME]
COUNT = st.sidebar.slider("显示K线根数", min_value=50, max_value=300, value=200)
MODEL_NAME = "qwen2:7b"  # 可改为 llama3.2:3b 等

IMAGE_FILE = f"{SYMBOL}_{PERIOD}_kline.png"

# ==================== 函数 ====================
def generate_kline_chart(symbol, period, count):
    try:
        if period in ["1", "5", "15", "30", "60"]:
            df = ak.futures_zh_minute_sina(symbol=symbol, period=period)
        else:
            df = ak.futures_zh_daily_sina(symbol=symbol)

        if df.empty or len(df) < 20:
            return None, None, "数据获取失败，请检查合约代码是否正确或已到期"

        if 'datetime' in df.columns:
            df.set_index('datetime', inplace=True)
        elif 'date' in df.columns:
            df.set_index('date', inplace=True)
        df.index = pd.to_datetime(df.index)
        df.sort_index(inplace=True)
        df.rename(columns={'open': 'Open', 'high': 'High', 'low': 'Low', 'close': 'Close', 'volume': 'Volume', 'hold': 'Hold'}, inplace=True)
        df = df[['Open', 'High', 'Low', 'Close', 'Volume', 'Hold']].astype(float)
        df = df.tail(count)

        close = df['Close']
        bb_middle = close.rolling(20).mean()
        bb_std = close.rolling(20).std()
        bb_upper = bb_middle + 2 * bb_std
        bb_lower = bb_middle - 2 * bb_std

        ema12 = close.ewm(span=12, adjust=False).mean()
        ema26 = close.ewm(span=26, adjust=False).mean()
        macd = ema12 - ema26
        signal = macd.ewm(span=9, adjust=False).mean()
        macd_bar = (macd - signal) * 2

        tr = pd.concat([df['High'] - df['Low'], (df['High'] - close.shift()).abs(), (df['Low'] - close.shift()).abs()], axis=1).max(axis=1)
        atr = tr.rolling(14).mean()

        indicators = {
            'bb_upper': bb_upper.iloc[-1],
            'bb_middle': bb_middle.iloc[-1],
            'bb_lower': bb_lower.iloc[-1],
            'macd': macd.iloc[-1],
            'signal': signal.iloc[-1],
            'macd_bar': macd_bar.iloc[-1],
            'atr': atr.iloc[-1],
        }

        add_plots = [
            mpf.make_addplot(close.rolling(5).mean(), color='#ffd700'),
            mpf.make_addplot(close.rolling(10).mean(), color='#ff6b35'),
            mpf.make_addplot(close.rolling(20).mean(), color='#4ecdc4'),
            mpf.make_addplot(bb_upper, color='#8888ff', alpha=0.6),
            mpf.make_addplot(bb_middle, color='#8888ff', alpha=0.8),
            mpf.make_addplot(bb_lower, color='#8888ff', alpha=0.6),
            mpf.make_addplot(macd, panel=1, color='white'),
            mpf.make_addplot(signal, panel=1, color='yellow'),
            mpf.make_addplot(macd_bar.clip(lower=0), type='bar', panel=1, color='#00ff88'),
            mpf.make_addplot(macd_bar.clip(upper=0), type='bar', panel=1, color='#ff4444'),
            mpf.make_addplot(atr, panel=2, color='#ff69b4'),
            mpf.make_addplot(df['Hold'], type='bar', panel=3, color='#9370db'),
        ]

        mc = mpf.make_marketcolors(up='#00ff88', down='#ff4444', wick={'up':'#00cc66', 'down':'#cc3333'})
        s = mpf.make_mpf_style(marketcolors=mc, gridstyle='-', gridcolor='#333333', figcolor='#1e1e1e', facecolor='#1e1e1e')

        mpf.plot(df, type='candle', style=s, volume=True, addplot=add_plots, panel_ratios=(6,2,2,2),
                 figsize=(16,10), savefig=IMAGE_FILE, tight_layout=True)

        return IMAGE_FILE, df, indicators, None
    except Exception as e:
        return None, None, None, f"生成K线图失败: {str(e)}"

# ==================== 主界面 ====================
col1, col2 = st.columns([3,1])
with col2:
    if st.button("🔄 刷新K线图", use_container_width=True):
        st.rerun()

with col1:
    st.info(f"当前合约：**{SYMBOL}** | 周期：**{PERIOD_NAME}** | 数据根数：**{COUNT}**")

with st.spinner("正在生成K线图..."):
    image_file, df, indicators, error = generate_kline_chart(SYMBOL, PERIOD, COUNT)

if error:
    st.error(error)
else:
    st.success(f"✅ K线图生成成功（更新时间：{datetime.now().strftime('%Y-%m-%d %H:%M')}）")
    st.image(image_file, use_container_width=True)

# ==================== AI分析（打字效果） ====================
st.markdown("---")
st.subheader("🤖 AI价格行为学分析")

if df is not None and indicators is not None:
    if st.button("启动AI分析", type="primary", use_container_width=True):
        latest = df.iloc[-1]
        prev = df.iloc[-2]
        high_20 = df['High'].tail(20).max()
        low_20 = df['Low'].tail(20).min()
        close_prices = df['Close'].tail(10).round(0).astype(int).tolist()

        data_summary = f"""
当前合约: {SYMBOL}
最新K线: 开{latest['Open']:.0f} 高{latest['High']:.0f} 低{latest['Low']:.0f} 收{latest['Close']:.0f}
最近20周期高点: {high_20:.0f}  低点: {low_20:.0f}
最近10根收盘价: {close_prices}
布林带: 上轨{indicators['bb_upper']:.0f} 中轨{indicators['bb_middle']:.0f} 下轨{indicators['bb_lower']:.0f}
MACD: DIF{indicators['macd']:.2f} DEA{indicators['signal']:.2f} 柱{indicators['macd_bar']:.2f}
ATR(14): {indicators['atr']:.0f}
"""

        prompt = f"""你是一位20年经验的期货价格行为学大师。基于以下真实数据，给出专业分析（用中文）：

{data_summary}

请覆盖：趋势、支撑阻力、形态、机构意图、交易策略（方向、入场、止损、目标、风报比、资金管理）。"""

        placeholder = st.empty()
        full_response = ""
        placeholder.markdown("🤔 正在思考并生成分析报告...")

        try:
            response = requests.post("http://localhost:11434/api/generate",
                                   json={"model": MODEL_NAME, "prompt": prompt, "stream": True},
                                   stream=True, timeout=300)

            for line in response.iter_lines():
                if line:
                    body = json.loads(line)
                    if "response" in body:
                        token = body["response"]
                        full_response += token
                        placeholder.markdown(full_response + "▌")
                    if body.get("done", False):
                        break

            placeholder.markdown(full_response)

        except Exception as e:
            st.error(f"AI调用失败：{e}（请确保Ollama正在运行并已拉取 {MODEL_NAME}）")
else:
    st.info("请先成功生成K线图后再进行AI分析")

"""
每日五大板块分析报告
输出：主线 / 龙头 / 相对强度 / 风险提示
"""

import os
import json
import time
import finnhub
import yfinance as yf
import pandas as pd
from datetime import date, datetime, timedelta
from openai import OpenAI

from indices import SECTORS

finnhub_client = finnhub.Client(api_key=os.environ.get("FINNHUB_API_KEY", ""))
openai_client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY", ""))

SECTOR_CN = {
    "美股": "US broad market",
    "AI硬件": "AI hardware semiconductors",
    "SaaS": "Software-as-a-Service cloud",
    "太空": "space economy",
    "生物科技": "biotech & life sciences",
}

REPORT_SYSTEM_PROMPT = (
    "你是一位专业的美股行业分析师。"
    "根据提供的行情数据和新闻，对指定板块进行简洁分析。"
    "严格按照以下JSON格式输出，不要添加额外内容：\n"
    "{\n"
    '  "主线": "当前板块最重要的驱动逻辑，1-2句话",\n'
    '  "龙头": "板块内今日表现最强的龙头股及原因，格式：TICKER - 原因",\n'
    '  "相对强度": "该板块相对大盘的强弱判断（强势/中性/弱势）及简短理由",\n'
    '  "风险提示": "当前板块面临的主要风险，1-2句话"\n'
    "}"
)


def get_curday():
    return date.today().strftime("%Y-%m-%d")


def n_days_before(date_string, n):
    d = datetime.strptime(date_string, "%Y-%m-%d") - timedelta(days=n)
    return d.strftime("%Y-%m-%d")


def fetch_price_changes(tickers: list[str], start: str, end: str) -> dict:
    """返回每只股票在区间内的涨跌幅和最新收盘价。"""
    results = {}
    try:
        raw = yf.download(tickers, start=start, end=end, progress=False, auto_adjust=True)
        close = raw["Close"] if "Close" in raw.columns else raw
        if close.empty:
            return results
        for ticker in tickers:
            if ticker not in close.columns:
                continue
            series = close[ticker].dropna()
            if len(series) < 2:
                continue
            pct = (series.iloc[-1] - series.iloc[0]) / series.iloc[0] * 100
            results[ticker] = {
                "pct_change": round(float(pct), 2),
                "latest_close": round(float(series.iloc[-1]), 2),
            }
    except Exception:
        pass
    return results


def fetch_sector_news(tickers: list[str], start: str, end: str, max_per_ticker=3) -> list[str]:
    """从 finnhub 抓取板块内各股新闻标题。"""
    headlines = []
    for ticker in tickers[:6]:  # 限制请求数量
        try:
            time.sleep(0.3)
            news = finnhub_client.company_news(ticker, _from=start, to=end)
            for n in news[:max_per_ticker]:
                headlines.append(f"[{ticker}] {n['headline']}")
        except Exception:
            pass
    return headlines


def build_sector_context(sector_name: str, tickers: list[str], curday: str) -> str:
    start = n_days_before(curday, 5)

    price_data = fetch_price_changes(tickers, start, curday)
    sorted_by_perf = sorted(price_data.items(), key=lambda x: x[1]["pct_change"], reverse=True)

    lines = [f"板块：{sector_name}（{SECTOR_CN[sector_name]}）", f"分析日期：{curday}", ""]

    lines.append("过去5日涨跌幅（前10）：")
    for ticker, info in sorted_by_perf[:10]:
        sign = "+" if info["pct_change"] >= 0 else ""
        lines.append(f"  {ticker}: {sign}{info['pct_change']}%  收盘 {info['latest_close']}")

    # 大盘对比
    spy_data = fetch_price_changes(["SPY"], start, curday)
    if "SPY" in spy_data:
        spy_pct = spy_data["SPY"]["pct_change"]
        sign = "+" if spy_pct >= 0 else ""
        lines.append(f"\nSPY（大盘基准）5日涨幅：{sign}{spy_pct}%")

    news = fetch_sector_news(tickers, start, curday)
    if news:
        lines.append("\n相关新闻（最近5日）：")
        for h in news[:12]:
            lines.append(f"  - {h}")

    return "\n".join(lines)


def analyze_sector(sector_name: str, tickers: list[str], curday: str) -> dict:
    context = build_sector_context(sector_name, tickers, curday)

    user_msg = (
        f"请根据以下数据分析【{sector_name}】板块的今日状况：\n\n{context}"
    )

    try:
        resp = openai_client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": REPORT_SYSTEM_PROMPT},
                {"role": "user", "content": user_msg},
            ],
            temperature=0.3,
            max_tokens=512,
        )
        raw = resp.choices[0].message.content.strip()
        result = json.loads(raw)
    except json.JSONDecodeError:
        result = {"原始输出": raw}
    except Exception as e:
        result = {"错误": str(e)}

    return result


def generate_daily_report(curday: str | None = None) -> str:
    if curday is None:
        curday = get_curday()

    lines = [
        "=" * 60,
        f"  每日五大板块分析报告  |  {curday}",
        "=" * 60,
    ]

    for sector_name, tickers in SECTORS.items():
        print(f"正在分析板块：{sector_name} ...")
        result = analyze_sector(sector_name, tickers, curday)

        lines.append(f"\n【{sector_name}】")
        lines.append(f"  主线      : {result.get('主线', 'N/A')}")
        lines.append(f"  龙头      : {result.get('龙头', 'N/A')}")
        lines.append(f"  相对强度  : {result.get('相对强度', 'N/A')}")
        lines.append(f"  风险提示  : {result.get('风险提示', 'N/A')}")

    lines.append("\n" + "=" * 60)
    lines.append("免责声明：以上内容仅供参考，不构成投资建议。")
    lines.append("=" * 60)

    return "\n".join(lines)


if __name__ == "__main__":
    import sys

    target_date = sys.argv[1] if len(sys.argv) > 1 else None
    report = generate_daily_report(target_date)
    print(report)

import os
from dotenv import load_dotenv
from typing import Dict, Any
import datetime
import yfinance as yf
from duckduckgo_search import DDGS
import pandas as pd

from azure.identity import DefaultAzureCredential
from azure.ai.agents import AgentsClient
from azure.ai.agents.models import FunctionTool, ToolSet, ListSortOrder, MessageRole

# -------------------------
# Custom Tools
# -------------------------
def fetch_stock_data(ticker: str = "HAL.NS", period: str = "1mo", interval: str = "1d") -> pd.DataFrame:
    """
    Fetch historical stock data using yfinance.
    Falls back to yesterday's close if today's data is missing.
    
    Parameters
    ----------
    ticker : str
        Stock ticker symbol (e.g., 'HAL.NS' for Hindustan Aeronautics Ltd on NSE)
    period : str
        Duration of history to fetch (default: '1mo')
    interval : str
        Data granularity (default: '1d')
    
    Returns
    -------
    pd.DataFrame
        DataFrame with historical stock prices
    """
    stock = yf.Ticker(ticker)
    df = stock.history(period=period, interval=interval)
    df.reset_index(inplace=True)

    # Ensure "Date" column exists as string
    df["Date"] = pd.to_datetime(df["Date"]).dt.date.astype(str)

    return df


def fetch_latest_news(query: str = "Hindustan Aeronautics Limited HAL stock India", max_results: int = 5) -> Dict[str, Any]:
    """
    Fetch a few recent headlines using DuckDuckGo News.
    Returns a dict with minimal headline info for the NewsAgent to reason on.
    """
    items = []
    with DDGS() as ddgs:
        for r in ddgs.news(query, max_results=max_results):
            # r has: title, url, source, date, body/excerpt
            items.append({
                "title": r.get("title"),
                "source": r.get("source"),
                "date": r.get("date"),
                "url": r.get("url"),
                "snippet": r.get("body") or r.get("excerpt") or r.get("snippet"),
            })
    return {"query": query, "fetched_at": datetime.datetime.utcnow().isoformat() + "Z", "items": items}

user_functions = {fetch_stock_data, fetch_latest_news}

# -------------------------
# Main Entry
# -------------------------
def main():
    # Clear the console
    os.system('cls' if os.name == 'nt' else 'clear')

    # Load environment variables
    load_dotenv()
    project_endpoint = os.getenv("PROJECT_ENDPOINT")
    model_deployment = os.getenv("MODEL_DEPLOYMENT_NAME")

    # Connect to Azure Agents
    agent_client = AgentsClient(
        endpoint=project_endpoint,
        credential=DefaultAzureCredential(
            exclude_environment_credential=True,
            exclude_managed_identity_credential=True
        )
    )

    with agent_client:
        # Register tools
        functions = FunctionTool(user_functions)
        toolset = ToolSet()
        toolset.add(functions)

        agent_client.enable_auto_function_calls(toolset)
        # Create agents
        trend_agent = agent_client.create_agent(
            model=model_deployment,
            name="TrendAgent",
            instructions="You are a stock trend analyst. Use the 'fetch_stock_data' function to retrieve the last N daily closing prices. "
                "Identify the short-term (last 30 days) price trend as UP, DOWN, or SIDEWAYS. "
                "Return a concise JSON ONLY with the following keys: "
                '{"as_of": "<date>", "trend": "up"|"down"|"sideways", "current_price": float, "recent_change_pct": float}.\n'
                "recent_change_pct = (last_close/first_close - 1)*100 rounded to 2 decimals.",
            toolset = toolset
        )

        news_agent = agent_client.create_agent(
            model=model_deployment,
            name="NewsAgent",
            instructions="You are a market news analyst. Summarize the latest financial or company news that could impact the stock's movement. "
                "Focus on events such as earnings, market sentiment, regulations, or sector-wide developments. "
                "Return the summary in a short JSON ONLY with keys: "
                '{"as_of": "<date>", "news_summary": "<short_summary>", "sentiment": "positive"|"negative"|"neutral"}',
            toolset=toolset
        )

        decision_agent = agent_client.create_agent(
            model=model_deployment,
            name="DecisionAgent",
            instructions=(
                "You are a financial advisor. Based on the analysis provided by the TrendAgent and NewsAgent:\n\n"
                "- Provide a final recommendation: **BUY**, **SELL**, or **HOLD**.\n"
                "- If BUY: suggest an entry price, a stop-loss level, and a target selling price.\n"
                "- If SELL: suggest a selling price, a stop-loss level, and a potential re-entry price if conditions improve.\n"
                "- Include an estimated risk probability (Low/Medium/High) based on uncertainty in news and trend analysis.\n\n"
                "⚡ Final Output Format (well-structured for readability):\n\n"
                "📊 Recommendation: BUY / SELL / HOLD\n"
                "💰 Entry Price: <value>\n"
                "🎯 Target Price: <value>\n"
                "🛑 Stop Loss: <value>\n"
                "📈 Risk Probability: Low / Medium / High\n"
                "📝 Reasoning: <short reasoning based on trends + news>"
            )
        )

        # Start thread
        thread = agent_client.threads.create()
        print(f"Agents ready: {trend_agent.name}, {news_agent.name}, {decision_agent.name}")


        # Loop for user interaction
        while True:
            ticker = input("Enter stock ticker (or type 'quit' to exit): ")
            if ticker.lower() == "quit":
                break

            # Step 1: Trend Agent
            agent_client.messages.create(thread_id=thread.id, role="user", content=f"Analyze {ticker} price trend.")
            run1 = agent_client.runs.create_and_process(thread_id=thread.id, agent_id=trend_agent.id)
            trend_msg = agent_client.messages.get_last_message_text_by_role(thread_id=thread.id, role=MessageRole.AGENT)
            print(f"\n--- Trend Agent ---\n{trend_msg.text.value if trend_msg else 'No response'}")

            # Step 2: News Agent
            agent_client.messages.create(thread_id=thread.id, role="user", content=f"Summarize recent news for {ticker}.")
            run2 = agent_client.runs.create_and_process(thread_id=thread.id, agent_id=news_agent.id)
            news_msg = agent_client.messages.get_last_message_text_by_role(thread_id=thread.id, role=MessageRole.AGENT)
            print(f"\n--- News Agent ---\n{news_msg.text.value if news_msg else 'No response'}")

            # Step 3: Decision Agent
            agent_client.messages.create(thread_id=thread.id, role="user", content=f"Give a final recommendation for {ticker} based on the above analyses.")
            run3 = agent_client.runs.create_and_process(thread_id=thread.id, agent_id=decision_agent.id)
            decision_msg = agent_client.messages.get_last_message_text_by_role(thread_id=thread.id, role=MessageRole.AGENT)
            print(f"\n--- Decision Agent ---\n{decision_msg.text.value if decision_msg else 'No response'}")

        # Conversation history
        print("\nConversation Log:\n")
        messages = agent_client.messages.list(thread_id=thread.id, order=ListSortOrder.ASCENDING)
        for message in messages:
            if message.text_messages:
                last_msg = message.text_messages[-1]
                print(f"{message.role}: {last_msg.text.value}\n")

        # Cleanup
        agent_client.delete_agent(trend_agent.id)
        agent_client.delete_agent(news_agent.id)
        agent_client.delete_agent(decision_agent.id)
        print("Deleted agents.")


if __name__ == "__main__":
    main()
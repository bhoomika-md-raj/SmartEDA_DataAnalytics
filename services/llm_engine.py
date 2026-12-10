import openai

openai.api_key = "YOUR_API_KEY"

def ask_ai(df, query):

    context = f"""
Rows: {len(df)}
Columns: {list(df.columns)}
Stats: {df.describe().to_string()}
"""

    prompt = f"""
You are AI like Julius AI, ThoughtSpot, Power BI Copilot, Databricks Genie.

DATA:
{context}

QUESTION:
{query}

Give business insights.
"""

    response = openai.ChatCompletion.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}]
    )

    return response["choices"][0]["message"]["content"]
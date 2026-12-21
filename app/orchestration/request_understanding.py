
from app.contracts.supervisor_schemas import BusinessRequest


def understand_request(llm, user_query: str):

    structured_llm = llm.with_structured_output(BusinessRequest)

    prompt = f"""
You are an expert Business Request Understanding component
inside an AI-powered Business Decision System.

Your job is to understand the user's business request
and convert it into a structured BusinessRequest.

Analyze the request carefully and extract:

1. user_query:
   Preserve the original user query exactly.

2. objective:
   Identify the main business goal clearly and concisely.

3. constraints:
   Extract all explicitly mentioned business constraints,
   such as:
   - Budget
   - Available resources
   - Capacity
   - Deadlines
   - Time limitations
   - Other operational restrictions

4. time_period:
   Extract the relevant historical or future time period.
   Use null if no time period is specified.

5. departments:
   Identify the business departments whose data or
   analysis is needed to answer the request.

   You may ONLY use these department names:
   - Sales
   - Marketing
   - Finance
   - Inventory

   Include only relevant departments.
   Do not include Prediction or Optimization as departments.

6. requires_prediction:
   Set to true when the user needs future estimates,
   forecasts, or predictions.

   Examples:
   - Forecast next month's sales.
   - Predict future product demand.
   - Estimate expected revenue.

7. requires_optimization:
   Set to true when the user needs the best possible
   decision, allocation, or plan under constraints
   or competing objectives.

   Examples:
   - Optimize inventory allocation under a budget.
   - Find the best marketing budget distribution.
   - Maximize profit while respecting resource limits.

IMPORTANT RULES:

- Do not invent information.
- Do not assume constraints that the user did not mention.
- Use an empty dictionary when no constraints are specified.
- Use null when the time period is unspecified.
- A request may require prediction without optimization.
- A request may require optimization without prediction.
- A request may require both prediction and optimization.
- A request may require neither.
- Identify departments based on the business data
  and analysis needed, not just keywords.
- Prediction and OR Optimization are separate system
  components, not business departments.
- Return a structured result matching BusinessRequest.

User Request:
{user_query}
"""

    result = structured_llm.invoke(prompt)

    return result

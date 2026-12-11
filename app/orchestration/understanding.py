from app.contracts.supervisor_schemas import BusinessRequest


def understand_request(llm, user_query: str) -> BusinessRequest:
    structured_llm = llm.with_structured_output(BusinessRequest)

    prompt = f"""
    You are a Business Request Understanding component.

    Analyze the user's business request and extract:
    1. The original user query.
    2. The main business objective.
    3. Explicit business constraints.
    4. The requested time period.
    5. Relevant business departments.
    6. Whether prediction is required.
    7. Whether optimization is required.

    Rules:
    - Do not invent missing information.
    - Use an empty dictionary for unknown constraints.
    - Use null for an unspecified time period.
    - Set prediction to true only when forecasting or estimating future outcomes is needed.
    - Set optimization to true when selecting the best allocation or plan under constraints is needed.

    User request:
    {user_query}
    """

    return structured_llm.invoke(prompt)
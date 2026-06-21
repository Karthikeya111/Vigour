"""
Research Agent — gathers destination intelligence using web search + weather/country tools.
"""
import os
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage, SystemMessage
from agents.state import TravelState
from tools.research_tools import web_search_destination, get_destination_details


RESEARCH_SYSTEM_PROMPT = """You are an expert travel researcher. Your job is to gather comprehensive 
intelligence about travel destinations. You have access to two tools:
1. web_search_destination — for searching real-time web content about the destination
2. get_destination_details — for weather forecasts, currency info, and country details

For any travel request, you must:
- Search for top attractions and hidden gems
- Research local culture, customs, and etiquette  
- Find safety information and travel advisories
- Look up seasonal weather and best travel periods
- Discover local food specialties and restaurant tips
- Find transportation options within the destination
- Research visa/entry requirements if relevant

Compile all findings into a well-organized research report that the Itinerary Planner can use.
Be thorough but structured. Use bullet points and clear sections."""


def research_agent(state: TravelState) -> dict:
    """Research agent node — executes web search and destination details tools."""
    req = state["request"]
    destination = req["destination"]
    travel_dates = req["travel_dates"]
    interests = req["interests"]
    num_travelers = req["num_travelers"]

    llm = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        temperature=0.3,
    )
    tools = [web_search_destination, get_destination_details]
    llm_with_tools = llm.bind_tools(tools)

    user_msg = f"""Research this travel request thoroughly:
    
Destination: {destination}
Travel Dates: {travel_dates}
Number of Travelers: {num_travelers}
Interests/Preferences: {interests}

Please:
1. Search for top attractions, activities and hidden gems in {destination}
2. Get weather forecasts and destination details for {destination}
3. Search for local food scene and best restaurants in {destination}
4. Search for safety tips and travel advice for {destination}
5. Look up transportation options within {destination}

Compile a comprehensive research report covering all findings."""

    messages = [
        SystemMessage(content=RESEARCH_SYSTEM_PROMPT),
        HumanMessage(content=user_msg),
    ]

    # Agentic loop — keep calling tools until model stops
    max_iterations = 6
    for _ in range(max_iterations):
        response = llm_with_tools.invoke(messages)
        messages.append(response)

        if not response.tool_calls:
            break

        # Execute each tool call
        from langchain_core.messages import ToolMessage
        for tool_call in response.tool_calls:
            tool_name = tool_call["name"]
            tool_args = tool_call["args"]
            tool_id = tool_call["id"]

            if tool_name == "web_search_destination":
                result = web_search_destination.invoke(tool_args)
            elif tool_name == "get_destination_details":
                result = get_destination_details.invoke(tool_args)
            else:
                result = f"Unknown tool: {tool_name}"

            messages.append(ToolMessage(content=str(result), tool_call_id=tool_id))

    # Final summarization call (no tools)
    llm_plain = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0.3)
    summary_prompt = f"""Based on all the research gathered above, write a comprehensive structured 
    research report for {destination} travel. Include sections: Overview, Top Attractions, 
    Local Food & Dining, Transportation, Weather & Climate, Safety & Tips, Cultural Notes, 
    Budget Indicators. Make it detailed and actionable for trip planning."""

    messages.append(HumanMessage(content=summary_prompt))
    final_response = llm_plain.invoke(messages)
    research_data = final_response.content

    return {
        "research_data": research_data,
        "workflow_stage": "planning",
        "messages": [HumanMessage(content=f"[Research completed for {destination}]")],
    }

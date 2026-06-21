"""
Tools for the Research Agent.
Tool 1: SerpAPI web search (mandatory)
Tool 2: Weather + currency info via open APIs
"""
import os
import json
import httpx
from langchain_core.tools import tool
from serpapi import GoogleSearch


@tool
def web_search_destination(query: str) -> str:
    """
    Search the web for destination information including attractions, tips,
    safety info, weather patterns, local culture and seasonal considerations.
    Use this to gather comprehensive information about the travel destination.
    """
    try:
        api_key = os.getenv("SERP_API_KEY", "")
        if not api_key:
            return f"[SERP_API_KEY not set] Cannot perform live search for: {query}. Returning placeholder — set SERP_API_KEY in your .env file."

        params = {
            "engine": "google",
            "q": query,
            "api_key": api_key,
            "num": 5,
        }
        search = GoogleSearch(params)
        results = search.get_dict()

        if "error" in results:
            return f"Search API error: {results['error']}"

        organic = results.get("organic_results", [])
        knowledge = results.get("knowledge_graph", {})

        formatted = []
        if knowledge:
            formatted.append(f"[Knowledge Panel] {knowledge.get('title', '')}: {knowledge.get('description', '')}")

        for r in organic[:5]:
            title = r.get("title", "")
            snippet = r.get("snippet", "")
            link = r.get("link", "")
            formatted.append(f"• {title}\n  {snippet}\n  Source: {link}")

        return "\n\n".join(formatted) if formatted else "No results found."

    except Exception as e:
        return f"Search error: {str(e)}"


@tool
def get_destination_details(destination: str) -> str:
    """
    Get weather forecasts, currency exchange info, and country details for a destination.
    Uses Open-Meteo (free, no key needed) for weather and RestCountries API for country data.
    Provides practical travel information to complement web search results.
    """
    try:
        results = {}

        # Geocode the destination using Open-Meteo's geocoding API
        geo_url = f"https://geocoding-api.open-meteo.com/v1/search?name={destination}&count=1&language=en&format=json"
        try:
            with httpx.Client(timeout=10) as client:
                geo_resp = client.get(geo_url)
                geo_data = geo_resp.json()
        except Exception as e:
            # Network not available (sandbox) — return structured placeholder
            return json.dumps({
                "note": "Live weather/country API not reachable in this environment. "
                        "In production, this tool fetches 7-day weather forecasts from Open-Meteo "
                        "and country data (currency, language, calling code) from RestCountries API. Error: " + str(e)[:80],
                "destination": destination,
                "typical_info": _get_static_destination_info(destination)
            }, indent=2)

        if not geo_data.get("results"):
            return json.dumps({
                "note": "Could not geocode destination",
                "destination": destination,
                "typical_info": _get_static_destination_info(destination)
            })

        loc = geo_data["results"][0]
        lat = loc["latitude"]
        lon = loc["longitude"]
        country_code = loc.get("country_code", "")
        country_name = loc.get("country", destination)
        city_name = loc.get("name", destination)

        results["location"] = {
            "city": city_name,
            "country": country_name,
            "country_code": country_code,
            "latitude": lat,
            "longitude": lon,
            "timezone": loc.get("timezone", "UTC"),
            "population": loc.get("population", "N/A")
        }

        # Get 7-day weather forecast
        weather_url = (
            f"https://api.open-meteo.com/v1/forecast?"
            f"latitude={lat}&longitude={lon}"
            f"&daily=temperature_2m_max,temperature_2m_min,precipitation_sum,windspeed_10m_max"
            f"&timezone=auto&forecast_days=7"
        )
        try:
            with httpx.Client(timeout=10) as client:
                weather_resp = client.get(weather_url)
                weather_data = weather_resp.json()

            if "daily" in weather_data:
                daily = weather_data["daily"]
                weather_summary = []
                for i in range(min(7, len(daily["time"]))):
                    weather_summary.append({
                        "date": daily["time"][i],
                        "max_temp_c": daily["temperature_2m_max"][i],
                        "min_temp_c": daily["temperature_2m_min"][i],
                        "precipitation_mm": daily["precipitation_sum"][i],
                        "wind_kmh": daily["windspeed_10m_max"][i],
                    })
                results["weather_forecast"] = weather_summary
        except Exception:
            results["weather_forecast"] = "Weather data unavailable"

        # Get country info
        if country_code:
            try:
                country_url = f"https://restcountries.com/v3.1/alpha/{country_code}"
                with httpx.Client(timeout=10) as client:
                    country_resp = client.get(country_url)
                    country_data = country_resp.json()

                if country_data and isinstance(country_data, list):
                    c = country_data[0]
                    currencies = c.get("currencies", {})
                    currency_info = {code: {"name": info.get("name",""), "symbol": info.get("symbol","")} for code, info in currencies.items()}
                    results["country_info"] = {
                        "capital": c.get("capital", ["N/A"])[0] if c.get("capital") else "N/A",
                        "currencies": currency_info,
                        "languages": list(c.get("languages", {}).values()),
                        "region": c.get("region", ""),
                        "driving_side": c.get("car", {}).get("side", "N/A"),
                    }
            except Exception:
                results["country_info"] = _get_static_country_info(destination)

        return json.dumps(results, indent=2)

    except Exception as e:
        return json.dumps({
            "error": str(e),
            "typical_info": _get_static_destination_info(destination)
        })


def _get_static_destination_info(destination: str) -> dict:
    """Returns curated static info for common destinations when live APIs are unavailable."""
    dest_lower = destination.lower()
    db = {
        "tokyo": {"climate": "Humid subtropical; cherry blossoms in March-April, hot humid summers, mild winters", "currency": "JPY (¥)", "language": "Japanese", "best_time": "March-May, Oct-Nov", "timezone": "JST UTC+9", "visa_note": "Visa-free for many nationalities up to 90 days"},
        "bali": {"climate": "Tropical; dry season May-Sep (ideal), wet season Nov-Mar", "currency": "IDR (Rp)", "language": "Bahasa Indonesia, Balinese", "best_time": "May-September", "timezone": "WITA UTC+8", "visa_note": "Visa on arrival available for 30 days ($35 USD)"},
        "paris": {"climate": "Oceanic; mild year-round, rainy winters, warm summers", "currency": "EUR (€)", "language": "French", "best_time": "April-June, Sep-Oct", "timezone": "CET UTC+1", "visa_note": "Schengen visa required for most non-EU nationals"},
        "new york": {"climate": "Humid continental; hot summers, cold winters, spring/fall ideal", "currency": "USD ($)", "language": "English", "best_time": "April-June, Sep-Nov", "timezone": "EST UTC-5", "visa_note": "ESTA required for Visa Waiver Program countries"},
        "london": {"climate": "Oceanic; cool and cloudy year-round, mild summers", "currency": "GBP (£)", "language": "English", "best_time": "June-August", "timezone": "GMT UTC+0", "visa_note": "eTA required from 2025 for many nationalities"},
        "dubai": {"climate": "Desert; very hot summers (40°C+), warm pleasant winters Oct-Apr", "currency": "AED (د.إ)", "language": "Arabic (English widely spoken)", "best_time": "November-March", "timezone": "GST UTC+4", "visa_note": "Visa on arrival or visa-free for many nationalities"},
        "singapore": {"climate": "Tropical rainforest; hot and humid year-round, heavy rainfall", "currency": "SGD (S$)", "language": "English, Mandarin, Malay, Tamil", "best_time": "February-April", "timezone": "SGT UTC+8", "visa_note": "Visa-free for most nationalities up to 30-90 days"},
    }
    for key, info in db.items():
        if key in dest_lower:
            return info
    return {"note": f"General travel info for {destination}. Live data requires network access."}


def _get_static_country_info(destination: str) -> dict:
    """Fallback static country info."""
    return _get_static_destination_info(destination)

"""
Tools for the Itinerary Planner Agent.
Tool 1: ChromaDB-backed travel knowledge base (places, activities, tips)
Tool 2: Budget allocator + packing list generator
"""
import os
import json
import re
from langchain_core.tools import tool
from langchain_chroma import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_core.documents import Document


# ── ChromaDB setup ────────────────────────────────────────────────────────────

CHROMA_DIR = os.path.join(os.path.dirname(__file__), "..", "chroma_db")
COLLECTION_NAME = "travel_knowledge"

_db_instance = None


def _get_or_create_db() -> Chroma:
    global _db_instance
    if _db_instance is not None:
        return _db_instance

    embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
    db = Chroma(
        collection_name=COLLECTION_NAME,
        persist_directory=CHROMA_DIR,
        embedding_function=embeddings,
    )

    # Seed with travel knowledge if collection is empty
    try:
        count = db._collection.count()
    except Exception:
        count = 0

    if count == 0:
        seed_docs = [
            Document(page_content="Budget travel tip: Street food is safe and authentic in most Asian countries. Always eat where locals eat.", metadata={"category": "budget", "region": "asia"}),
            Document(page_content="Europe travel: The Eurail pass offers unlimited train travel across 33 countries. Book at least 3 months in advance for peak summer.", metadata={"category": "transport", "region": "europe"}),
            Document(page_content="Packing essentials for beach destinations: reef-safe sunscreen, light linen clothes, a dry bag for electronics, flip flops, and a sarong that doubles as a towel.", metadata={"category": "packing", "type": "beach"}),
            Document(page_content="Packing essentials for cold mountain destinations: thermal base layers, waterproof jacket, merino wool socks, hand warmers, and lip balm.", metadata={"category": "packing", "type": "mountain"}),
            Document(page_content="Budget allocation guideline: Accommodation 35%, Food 25%, Transport 20%, Activities 15%, Shopping/Misc 5% of total daily budget.", metadata={"category": "budget", "type": "allocation"}),
            Document(page_content="Tokyo travel tip: Get a Suica or Pasmo IC card for seamless transit. 7-Eleven, FamilyMart and Lawson are 24/7 and stock surprisingly good hot meals.", metadata={"category": "tips", "destination": "Tokyo"}),
            Document(page_content="Paris travel tip: Buy a Navigo Semaine pass for unlimited metro/bus/RER on a weekly basis. Visit museums on first Sunday of the month for free entry.", metadata={"category": "tips", "destination": "Paris"}),
            Document(page_content="Bali travel tip: Hire a local driver for the day (~$40-60 USD) to visit multiple temples. Respect the dress code – sash and sarong required at all Hindu temples.", metadata={"category": "tips", "destination": "Bali"}),
            Document(page_content="New York travel tip: Get the 7-day unlimited MetroCard. The High Line, Central Park, and Staten Island Ferry are free. Book Broadway shows on TKTS for 50% off.", metadata={"category": "tips", "destination": "New York"}),
            Document(page_content="Safety tip: Always share your itinerary with someone at home. Keep digital and physical copies of your passport. Travel insurance is essential for any international trip.", metadata={"category": "safety", "type": "general"}),
            Document(page_content="Photography tip: Golden hour (1hr after sunrise, 1hr before sunset) provides the best light for outdoor attractions. Most popular sites are less crowded early morning.", metadata={"category": "photography", "type": "general"}),
            Document(page_content="Restaurant timing: Avoid tourist-trap restaurants near major landmarks. Walk 2-3 blocks away for better prices and authentic food. Lunch menus are usually 30-40% cheaper than dinner.", metadata={"category": "food", "type": "general"}),
            Document(page_content="Family travel with kids: Book accommodations with kitchen access. Carry healthy snacks to avoid meltdowns. Schedule downtime every afternoon. Kids under 5 usually get free museum entry.", metadata={"category": "family", "type": "general"}),
            Document(page_content="Solo travel safety: Stay in hostel common areas to meet other travelers. Join group tours for day trips. Trust your instincts and always have offline maps downloaded.", metadata={"category": "safety", "type": "solo"}),
            Document(page_content="Romantic travel: Sunset cruises, private cooking classes, and wine tastings create memorable couple experiences. Avoid peak tourist hours at major attractions.", metadata={"category": "romantic", "type": "general"}),
        ]
        db.add_documents(seed_docs)

    _db_instance = db
    return db


@tool
def query_travel_knowledge(query: str, k: int = 5) -> str:
    """
    Search the travel knowledge base (ChromaDB) for relevant tips, packing lists,
    destination-specific advice, budget strategies, and travel best practices.
    Use this to enrich the itinerary with expert travel knowledge.
    """
    try:
        db = _get_or_create_db()
        docs = db.similarity_search(query, k=k)
        if not docs:
            return "No relevant knowledge found in the database."
        results = []
        for i, doc in enumerate(docs, 1):
            meta = doc.metadata
            meta_str = ", ".join(f"{k}={v}" for k, v in meta.items()) if meta else ""
            results.append(f"{i}. [{meta_str}]\n   {doc.page_content}")
        return "\n\n".join(results)
    except Exception as e:
        return f"Knowledge base error: {str(e)}"


@tool
def allocate_budget_and_packing(
    destination: str,
    num_days: int,
    num_travelers: int,
    total_budget_usd: float,
    trip_type: str = "mixed"
) -> str:
    """
    Calculate a detailed budget breakdown per category per day and generate
    a tailored packing list. trip_type can be: beach, mountain, city, mixed, adventure.
    Returns a structured JSON with daily budget, total allocation and packing list.
    """
    try:
        # Budget allocation ratios by trip type
        allocations = {
            "beach":     {"accommodation": 0.30, "food": 0.20, "transport": 0.15, "activities": 0.25, "shopping": 0.10},
            "mountain":  {"accommodation": 0.35, "food": 0.20, "transport": 0.25, "activities": 0.15, "shopping": 0.05},
            "city":      {"accommodation": 0.35, "food": 0.25, "transport": 0.20, "activities": 0.15, "shopping": 0.05},
            "adventure": {"accommodation": 0.25, "food": 0.20, "transport": 0.20, "activities": 0.30, "shopping": 0.05},
            "mixed":     {"accommodation": 0.35, "food": 0.25, "transport": 0.20, "activities": 0.15, "shopping": 0.05},
        }
        ratios = allocations.get(trip_type.lower(), allocations["mixed"])

        daily_budget = total_budget_usd / num_days if num_days > 0 else total_budget_usd
        per_person_daily = daily_budget / num_travelers if num_travelers > 0 else daily_budget

        breakdown = {
            category: {
                "daily_total": round(daily_budget * ratio, 2),
                "daily_per_person": round(per_person_daily * ratio, 2),
                "trip_total": round(total_budget_usd * ratio, 2),
            }
            for category, ratio in ratios.items()
        }

        # Packing lists by type
        base_packing = [
            "Passport + photocopies", "Travel insurance documents", "Prescription medications",
            "Phone charger + universal adapter", "Power bank", "Reusable water bottle",
            "First aid kit (band-aids, antiseptic, pain relievers)", "Sunglasses",
            "Comfortable walking shoes", "Hand sanitizer + face masks"
        ]
        type_packing = {
            "beach":     ["Swimwear (2-3 sets)", "Reef-safe sunscreen SPF50+", "Rashguard", "Flip flops", "Dry bag", "Sarong/beach towel", "After-sun lotion", "Underwater camera"],
            "mountain":  ["Thermal base layers", "Waterproof hiking boots", "Rain jacket", "Trekking poles", "Merino wool socks (3-4 pairs)", "Fleece mid-layer", "Headlamp + spare batteries", "Lip balm SPF"],
            "city":      ["Smart casual outfits", "Comfortable city-walk shoes", "Lightweight day bag/backpack", "Portable WiFi or local SIM", "Collapsible umbrella", "Museum/attraction passes (pre-booked)"],
            "adventure": ["Moisture-wicking quick-dry clothes", "Helmet (if not rented)", "Gloves", "Knee pads", "GoPro or action camera", "Energy bars", "Electrolyte sachets"],
            "mixed":     ["Versatile clothing layers", "Day backpack 20-30L", "Lightweight rain jacket", "Portable door lock", "Laundry bag"],
        }
        packing = base_packing + type_packing.get(trip_type.lower(), type_packing["mixed"])

        result = {
            "destination": destination,
            "trip_summary": {
                "days": num_days,
                "travelers": num_travelers,
                "trip_type": trip_type,
                "total_budget_usd": total_budget_usd,
                "daily_budget_usd": round(daily_budget, 2),
                "per_person_daily_usd": round(per_person_daily, 2),
            },
            "budget_breakdown": breakdown,
            "budget_tips": [
                f"Reserve 10% emergency fund: ${round(total_budget_usd * 0.10, 2)}",
                "Book accommodation & flights 6-8 weeks in advance for best rates",
                "Use local ATMs over airport currency exchange to save 5-8%",
                "Buy city tourist passes for attractions if visiting 3+ museums/day",
            ],
            "packing_list": packing,
        }
        return json.dumps(result, indent=2)

    except Exception as e:
        return json.dumps({"error": str(e)})

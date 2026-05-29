import json
from langchain_core.tools import tool
from pathlib import Path
from observability.logger import retrieval_logger

BASE_DIR = Path(__file__).resolve().parent.parent
DATASET_PATH = BASE_DIR / "laptop_store_dataset.json"

def _load_laptops():
    if not DATASET_PATH.exists():
        return []
    with open(DATASET_PATH, "r", encoding="utf-8") as f:
        return json.load(f)

@tool
def filter_by_price_tool(max_price: int, min_price: int = 0) -> str:
    """
    Use this tool to find laptops strictly within a specific budget.
    Useful when the user gives a hard price limit (e.g. "under 60000").
    Returns a list of laptops that match the criteria.
    """
    retrieval_logger.info(f"Tool Call: filter_by_price_tool(min={min_price}, max={max_price})")
    laptops = _load_laptops()
    matches = [l for l in laptops if isinstance(l.get("price"), (int, float)) and min_price <= l["price"] <= max_price]
    
    if not matches:
        return f"No laptops found between {min_price} and {max_price}."
    
    # Return top 5 to avoid context overflow
    res = [f"{m['brand']} {m['laptop_name']} (₹{m['price']})" for m in matches[:5]]
    return f"Found {len(matches)} laptops. Top matches: " + ", ".join(res)

@tool
def filter_by_ram_tool(ram_size: str) -> str:
    """
    Use this tool to find laptops with a specific RAM size (e.g. '16GB' or '32GB').
    """
    retrieval_logger.info(f"Tool Call: filter_by_ram_tool(ram={ram_size})")
    laptops = _load_laptops()
    matches = [l for l in laptops if str(l.get("ram", "")).lower() == ram_size.lower()]
    
    if not matches:
        return f"No laptops found with {ram_size} RAM."
        
    res = [f"{m['brand']} {m['laptop_name']} (₹{m['price']})" for m in matches[:5]]
    return f"Found {len(matches)} laptops. Top matches: " + ", ".join(res)

def get_all_tools():
    return [filter_by_price_tool, filter_by_ram_tool]

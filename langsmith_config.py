import os
from observability.logger import app_logger

def setup_langsmith():
    """
    Sets up LangSmith tracing environment variables.
    Requires LANGCHAIN_API_KEY in the environment or .env.
    """
    api_key = os.getenv("LANGCHAIN_API_KEY")
    if not api_key:
        app_logger.warning("LANGCHAIN_API_KEY not found. LangSmith tracing will be disabled.")
        return False
        
    os.environ["LANGCHAIN_TRACING_V2"] = "true"
    os.environ["LANGCHAIN_PROJECT"] = os.getenv("LANGCHAIN_PROJECT", "AI_Laptop_Store_Prod")
    os.environ["LANGCHAIN_ENDPOINT"] = "https://api.smith.langchain.com"
    
    app_logger.info("LangSmith tracing successfully enabled.")
    return True

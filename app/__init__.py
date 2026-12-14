from dotenv import load_dotenv

# Load .env before any submodule reads configuration at import time.
# Existing process environment variables still win.
load_dotenv()

import sys

from dotenv import load_dotenv
from loguru import logger

# Load .env before any submodule reads configuration at import time.
# Existing process environment variables still win.
load_dotenv()

# Loguru's default sink prints the variables in tracebacks, which hold user text.
logger.remove()
if sys.stderr:
    logger.add(sys.stderr, diagnose=False)

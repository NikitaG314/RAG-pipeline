import os

# The rag modules create an OpenAI client at import time.
# A dummy key is enough: no network calls are made by these tests.
os.environ.setdefault("OPENAI_API_KEY", "ci-dummy-key")

import os
import tempfile

# Isolated data dir + offline mock LLM for every test run (must be set before importing shbi).
os.environ["SHBI_DATA_DIR"] = tempfile.mkdtemp(prefix="shbi_test_")
os.environ["SHBI_MOCK_LLM"] = "1"

"""Makes app/server.py importable and keeps test downloads out of /models. Runs before the tests import it."""
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "app"))
test_root = Path(tempfile.gettempdir()) / "inference-server-tests"
os.environ["MODELS_DIR"] = str(test_root / "models")
# Also here: a test may import diffusers (and so huggingface_hub) before server.py sets it.
os.environ["HF_HOME"] = os.environ["MODELS_DIR"]
os.environ["LORA_DIR"] = str(test_root / "loras")
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

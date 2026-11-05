"""Keep test downloads out of /models. Must run before server.py is imported."""
import os
import tempfile
from pathlib import Path

test_root = Path(tempfile.gettempdir()) / "inference-server-tests"
os.environ["MODELS_DIR"] = str(test_root / "models")
os.environ["LORA_DIR"] = str(test_root / "loras")
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

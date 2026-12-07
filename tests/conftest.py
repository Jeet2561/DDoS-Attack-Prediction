import os
import tempfile

os.environ.setdefault("DDOS_DATA_DIR", tempfile.mkdtemp(prefix="ddos_sentinel_test_"))
os.environ.setdefault("DDOS_DEFAULT_SAMPLE_LIMIT", "600")
os.environ.setdefault("DDOS_DEFAULT_N_ESTIMATORS", "24")

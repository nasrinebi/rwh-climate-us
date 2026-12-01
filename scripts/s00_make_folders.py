"""Step 0. Create the project folder tree under the root in config.yml.

    python scripts\\s00_make_folders.py
"""
from common import get_logger, load_config, paths

cfg = load_config()
log = get_logger("s00_make_folders", cfg)
for name, p in paths(cfg).items():
    p.mkdir(parents=True, exist_ok=True)
    log.info("%-15s %s", name, p)
log.info("folder tree ready")

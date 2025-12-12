<!-- 3810c2e3-b0bc-44b6-a57a-924de73e49fc c8cc6a0d-9035-46a9-b78f-81f796246671 -->
# Sync 3LC Dashboard Changes to Local Dataset

## Problem

The `check` command reads from local files, which don't reflect edits made in the 3LC Dashboard. Training works correctly (uses 3LC tables), but dataset analysis shows stale data.

## Solution

### 1. Add `tables` Command (Inspect 3LC Tables)

Add a new CLI command to [src/weed_detect/main.py](src/weed_detect/main.py) with subcommands:

```bash
# List available table versions
python -m weed_detect.main tables list

# Show stats from 3LC tables (like 'check' but reads from 3LC)
python -m weed_detect.main tables stats

# Show diff between local files and 3LC table
python -m weed_detect.main tables diff
```

### 2. Add Export Functionality  

Add `export_tables()` function to [src/weed_detect/data.py](src/weed_detect/data.py):

```python
def export_tables(cfg, output_dir=None, table_urls=None):
    """Export 3LC tables to YOLO format, overwriting local dataset."""
    table = tlc.Table.from_url(url).latest()
    table.export(output_path)  # Uses 3LC's built-in YOLO export
```

Add CLI support:

```bash
# Export latest 3LC tables to local YOLO format
python -m weed_detect.main tables export

# Export specific table version
python -m weed_detect.main tables export --url "table/url/from/dashboard"
```

### 3. Key Files to Modify

- `src/weed_detect/data.py` - Add `export_tables()`, `get_table_stats()`, `compare_local_vs_tables()`
- `src/weed_detect/main.py` - Add `tables` subcommand with list/stats/diff/export actions

### 4. Usage After Implementation

```bash
# See what's in your 3LC tables
uv run python -m weed_detect.main tables stats

# Compare local files vs 3LC tables  
uv run python -m weed_detect.main tables diff

# Sync 3LC edits to local files
uv run python -m weed_detect.main tables export
```

### To-dos

- [ ] Add get_table_stats(), export_tables(), compare_tables() to data.py
- [ ] Add 'tables' subcommand to main.py with list/stats/diff/export actions
- [ ] Test the new tables command workflow end-to-end
"""Create an independent source copy; share only immutable, hashed model files."""
import shutil
import sys
from pathlib import Path

source=Path.cwd()
destination=Path(sys.argv[1]).resolve()
if destination.exists():
    raise FileExistsError(destination)
destination.mkdir(parents=True)
for name in ['qwenbench','scripts','tests','configs','pyproject.toml','README.md']:
    item=source/name
    if item.is_dir():
        shutil.copytree(item,destination/name,ignore=shutil.ignore_patterns('__pycache__'))
    else:
        shutil.copy2(item,destination/name)
(destination/'data').mkdir()
for item in (source/'data').iterdir():
    if item.is_file():
        shutil.copy2(item,destination/'data'/item.name)
(destination/'models').symlink_to(source/'models',target_is_directory=True)
print(destination)

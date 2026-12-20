"""Download the immutable Granite Base revision. Requires huggingface_hub."""
from pathlib import Path

from huggingface_hub import snapshot_download

REPO = 'ibm-granite/granite-3.1-1b-a400m-base'
REV = '408b6e90baab8cf24f4aa9f8e19703ffa0a53b29'


if __name__ == '__main__':
  snapshot_download(repo_id=REPO, revision=REV, local_dir=Path('base'), max_workers=4)

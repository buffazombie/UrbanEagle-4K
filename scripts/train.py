"""Run a released training configuration with explicit portable paths."""
import argparse
import json
import subprocess
import sys
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument('--encoder', choices=['qwen', 'siglip'], required=True)
p.add_argument('--data-root', required=True, help='Replace with your dataset path (development pool, not test).')
p.add_argument('--model-path', required=True, help='Replace with your local pretrained model path.')
p.add_argument('--output-dir', required=True)
p.add_argument('--print-only', action='store_true')
a = p.parse_args()
root = Path(__file__).resolve().parents[1]
config = json.loads((root / 'configs' / (a.encoder + '_training.json')).read_text())
config.update(data_root=a.data_root, model_path=a.model_path, output_dir=a.output_dir)
cmd = [sys.executable, str(root / 'gtr' / ('train_gtr_' + a.encoder + '_router_only.py'))]
for key, value in config.items():
    if isinstance(value, bool):
        if value:
            cmd.append('--' + key.replace('_', '-'))
        elif key in ['augment', 'lr_scheduler']:
            cmd.append('--no-' + key.replace('_', '-'))
    elif value is not None:
        cmd.extend(['--' + key.replace('_', '-'), str(value)])
if a.print_only:
    import shlex
    print(shlex.join(cmd))
else:
    subprocess.run(cmd, check=True)

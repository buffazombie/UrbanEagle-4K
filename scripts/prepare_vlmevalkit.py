"""Export portable benchmark QA as local VLMEvalKit custom-MCQ TSV files."""
import argparse
import csv
import json
from pathlib import Path

TASKS = ['observation_condition', 'scene_grounding', 'textual_element_grounding',
         'object_grounding', 'functional_role_attribution', 'event_analysis']


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1])
    p.add_argument('--output-dir', type=Path, required=True, help='Your VLMEvalKit LMUData directory')
    p.add_argument('--overwrite', action='store_true')
    a = p.parse_args()
    root = a.root.resolve()
    full = json.loads((root / 'data/benchmark_full.json').read_text())
    test = json.loads((root / 'data/gtr_test423.json').read_text())
    groups = {'UrbanEagle4K_full': full, 'UrbanEagle4K_gtr_test423': test}
    groups.update({'UrbanEagle4K_' + task: [r for r in full if r['task'] == task] for task in TASKS})
    a.output_dir.mkdir(parents=True, exist_ok=True)
    for name in groups:
        path = a.output_dir / (name + '.tsv')
        if path.exists() and not a.overwrite:
            raise FileExistsError(f'{path}: use --overwrite to replace existing exports')
    for row in full + test:
        path = (root / row['image_path']).resolve()
        if not path.is_file():
            raise FileNotFoundError(f'Extract the image archive first: {path}')
    fields = ['index', 'qa_id', 'question', 'A', 'B', 'C', 'D', 'answer',
              'category', 'l2-category', 'image_path']
    for name, rows in groups.items():
        with (a.output_dir / (name + '.tsv')).open('w', encoding='utf-8', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=fields, delimiter='\t')
            writer.writeheader()
            for idx, row in enumerate(rows):
                record = {k: row.get(k, '') for k in fields}
                record.update(index=idx, category=row['task'],
                              image_path=str((root / row['image_path']).resolve()))
                writer.writerow(record)
        print(f'{name}: {len(rows)} QA')
    print('Set LMUData to this output directory when running VLMEvalKit.')


if __name__ == '__main__':
    main()

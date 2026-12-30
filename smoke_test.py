"""Check the notebook pipeline with generated images and temporary artifacts."""
from contextlib import chdir
import csv
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib
import nbformat
from PIL import Image
import torch

matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    torch.set_num_threads(1)
    notebook = nbformat.read(Path(__file__).with_name('experiment.ipynb'), as_version=4)
    nbformat.validate(notebook)
    with TemporaryDirectory() as scratch, chdir(scratch):
        root = Path('data/Vehicles')
        supplied_test = root == Path('data')
        labels = ('FAKE', 'REAL') if supplied_test else ('a', 'b')
        for split in (['train', 'test'] if supplied_test else ['']):
            for cls, color in zip(labels, (80, 190)):
                folder = root / split / cls
                folder.mkdir(parents=True)
                for i in range(4):
                    rgb = (color, 40 * i, 80 if split == 'test' else 40)
                    Image.new('RGB', (64, 48), rgb).save(folder / f'{i}.png')

        scope = {}
        for cell in notebook.cells:
            if cell.cell_type != 'code':
                continue
            exec(compile(cell.source, cell.id, 'exec'), scope)
            if cell.id == 'step-03':
                scope.update(EPOCHS=1, BATCH_SIZE=2, PRETRAINED=False, device=torch.device('cpu'))
                scope['tqdm'] = lambda iterator, **kwargs: iterator
            elif cell.id == 'step-07':
                train, val, test = (scope['splits'][k] for k in ('train', 'val', 'test'))
                assert train.dataset.transform is scope['train_transform']
                assert val.dataset.transform is scope['eval_transform']
                assert set(train.indices).isdisjoint(val.indices)
                used = set(train.indices) | set(val.indices)
                if supplied_test:
                    assert test.transform is scope['eval_transform']
                    assert {p for p, _ in train.dataset.samples}.isdisjoint(p for p, _ in test.samples)
                else:
                    assert test.dataset.transform is scope['eval_transform']
                    assert used.isdisjoint(test.indices)
                    used.update(test.indices)
                assert used == set(range(len(train.dataset)))

        out = scope['OUT']
        metrics = json.loads((out / 'metrics.json').read_text())
        history = json.loads((out / 'history.json').read_text())
        assert len(history) == metrics['best_epoch'] == 1
        assert all(math.isfinite(value) for value in history[0].values())
        assert math.isfinite(metrics['test_loss'])
        assert scope['best']['classes'] == list(labels)
        with (out / 'confusion.csv').open(newline='', encoding='utf-8') as file:
            rows = list(csv.reader(file))
        assert rows[0][1:] == [r[0] for r in rows[1:]] == list(labels)
        matrix = [[int(v) for v in r[1:]] for r in rows[1:]]
        assert sum(map(sum, matrix)) == metrics['test_images'] == len(test)
        assert sum(r[i] for i, r in enumerate(matrix)) / len(test) == metrics['test_accuracy']
        plt.close('all')
        print('PASS: splits, training, checkpoint, held-out metrics and exports')


if __name__ == '__main__':
    main()

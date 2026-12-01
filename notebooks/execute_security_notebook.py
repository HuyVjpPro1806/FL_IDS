"""Run notebook 05 and save its rich outputs after every cell, including errors."""
import argparse
from pathlib import Path
import nbformat
from nbclient import NotebookClient


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--setup-only', action='store_true', help='Execute preparation cells, stop before training.')
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    path = root/'notebooks/05_robust_aggregation.ipynb'
    book = nbformat.read(path, as_version=4)
    client = NotebookClient(book, timeout=None, kernel_name=book.metadata.kernelspec.name,
                            resources={'metadata': {'path': str(root)}})
    try:
        with client.setup_kernel():
            for index, cell in enumerate(book.cells):
                if args.setup_only and 'training' in cell.metadata.get('tags', []):
                    break
                print('CELL', index, flush=True)
                try:
                    client.execute_cell(cell, index)
                finally:
                    nbformat.write(book, path)
    finally:
        nbformat.write(book, path)
    print('NOTEBOOK05_SETUP_SAVED' if args.setup_only else 'NOTEBOOK05_ALL_OUTPUTS_SAVED', flush=True)


if __name__ == '__main__':
    main()

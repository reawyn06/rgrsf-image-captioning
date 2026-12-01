"""Export readable captions separately from official evaluation predictions."""
import argparse
import json
from pathlib import Path

INVALID_ENDINGS = {'with', 'a', 'an', 'the', 'and', 'in', 'of', 'on'}


def bad_ending(tokens):
    return bool(tokens) and tokens[-1].lower().rstrip('.,!?;:') in INVALID_ENDINGS


def clean_caption(caption):
    tokens = [word for word in caption.split() if word.lower().strip('.,!?;:') != '<unk>']
    while bad_ending(tokens):
        tokens.pop()
    return ' '.join(tokens)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('predictions', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    rows = json.loads(args.predictions.read_text(encoding='utf-8'))
    clean = [dict(row, caption=clean_caption(row['caption'])) for row in rows]
    with args.output.open('x', encoding='utf-8') as stream:
        json.dump(clean, stream, ensure_ascii=False, indent=2)
    print(f'Modified captions: {sum(a != b for a, b in zip(rows, clean))}/{len(rows)}')
    print(f'Empty captions after cleanup: {sum(not row["caption"] for row in clean)}')


if __name__ == '__main__':
    main()

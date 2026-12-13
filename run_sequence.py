import argparse
from pathlib import Path

from price_offer.sequence import train_sequence
from run_enhanced import DEFAULT_DATA, ROOT, evaluate_scores, load_inputs, save_scores


def main() -> None:
    parser = argparse.ArgumentParser(description='Обучение модели, которая читает реплики вокруг цены')
    parser.add_argument('--data', type=Path, default=DEFAULT_DATA)
    parser.add_argument('--output', type=Path, default=ROOT / 'outputs' / 'enhanced')
    parser.add_argument('--pretrained', type=Path, help='Локальный чекпойнт RuBERT')
    parser.add_argument('--epochs', type=int, default=6)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error('--epochs должно быть положительным')

    name = 'rubert' if args.pretrained else 'sequence'
    args.output.mkdir(parents=True, exist_ok=True)
    print('Готовлю последовательности текста и позиции сумм.', flush=True)
    inputs = load_inputs(args.data)
    scores = train_sequence(inputs, args.epochs, args.pretrained)
    save_scores(args.output, name, scores, inputs)
    report = args.output / name
    report.mkdir(exist_ok=True)
    evaluate_scores(inputs, scores, report, report / 'answer.csv')


if __name__ == '__main__':
    main()

import argparse
from pathlib import Path

from price_offer.span_qa import train_span_reader
from price_offer.data import clean_train, read_chats
from run_enhanced import DEFAULT_DATA, ROOT, build_inputs, evaluate_scores, load_inputs, load_scores, save_scores


def main() -> None:
    parser = argparse.ArgumentParser(description='Извлечение границ цены в сегментах диалога')
    parser.add_argument('--data', type=Path, default=DEFAULT_DATA)
    parser.add_argument('--checkpoint', type=Path, default=ROOT / 'outputs' / 'rubert')
    parser.add_argument('--output', type=Path, default=ROOT / 'outputs' / 'enhanced')
    parser.add_argument('--epochs', type=int, default=6)
    parser.add_argument('--max-tokens', type=int, default=88)
    parser.add_argument('--batch-budget', type=int, default=3600)
    parser.add_argument('--trainable-layers', type=int, default=1)
    parser.add_argument('--refit', action='store_true', help='Дообучить на всём train с прежними оценками dev')
    args = parser.parse_args()
    if args.epochs < 1 or args.trainable_layers < 1 or args.max_tokens < 48 or args.batch_budget < args.max_tokens:
        parser.error('Укажи положительное число эпох и батч не меньше одного сегмента')
    args.output.mkdir(parents=True, exist_ok=True)
    if args.refit and not (args.output / 'span_qa.npz').exists():
        parser.error('Подготовь отложенные оценки первым запуском без --refit')
    data = load_inputs(args.data, include_fit=not args.refit)
    if args.refit:
        previous = load_scores(args.output, ['span_qa'], data)
        data['fit'] = build_inputs(clean_train(read_chats(args.data, 'train')))
    scores = train_span_reader(data, args.checkpoint, args.epochs, args.max_tokens, args.batch_budget,
                               args.trainable_layers, independent_dev=not args.refit)
    if args.refit:
        scores['dev'] = previous['dev']
    name = 'span_qa_full' if args.refit else 'span_qa'
    save_scores(args.output, name, scores, data)
    report = args.output / name
    report.mkdir(exist_ok=True)
    evaluate_scores(data, scores, report, report / 'answer.csv')


if __name__ == '__main__':
    main()

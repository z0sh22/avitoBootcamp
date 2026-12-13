import argparse
import json
from hashlib import file_digest
from pathlib import Path

from price_offer.data import write_answer
from price_offer.submission import SPLITS, load_replay
from run_enhanced import add_ensemble, load_inputs, load_scores
from run_target import evaluate_routes


ROOT = Path(__file__).resolve().parent
ARTIFACTS = ROOT / 'artifacts'
SCORE_MODELS = ('baseline', 'context_full', 'rubert', 'sequence', 'presence', 'span_qa_full')


def main() -> None:
    parser = argparse.ArgumentParser(description='Воспроизвести отправленную сборку Avito Bootcamp')
    parser.add_argument('--data', type=Path, required=True, help='Исходный ZIP или каталог с train.csv, val.csv и test.csv')
    parser.add_argument('--out', type=Path, default=Path('answer.csv'), help='Путь итогового CSV')
    parser.add_argument('--validate', action='store_true', help='Посчитать историческую проверку пяти фолдов с разбором')
    parser.add_argument('--metrics', type=Path, help='Сохранить агрегированные метрики запуска')
    args = parser.parse_args()

    inputs = load_inputs(args.data, include_fit=False)
    scores = load_scores(ARTIFACTS / 'scores', SCORE_MODELS, inputs)
    add_ensemble(inputs, scores)
    chats = {split: inputs[split].chats for split in SPLITS}
    candidates, decisions = load_replay(ARTIFACTS / 'replay.npz', chats)
    result, report = evaluate_routes(chats, candidates, decisions, service_presence_only=True,
                                     semantic_filter=True, calibration=(inputs, scores), check_price_source=True,
                                     service_confidence=True, validate_routing=args.validate)
    write_answer(args.out, chats['test'], result['test'])
    with args.out.open('rb') as stream:
        digest = file_digest(stream, 'sha256').hexdigest()
    if args.metrics is not None:
        args.metrics.parent.mkdir(parents=True, exist_ok=True)
        args.metrics.write_text(json.dumps(report | {'answer_sha256': digest}, indent=2) + '\n', encoding='utf-8')
    print(f'{args.out.name} | {len(chats["test"])} строк | SHA-256 {digest}', flush=True)


if __name__ == '__main__':
    main()

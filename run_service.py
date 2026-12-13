import argparse
from pathlib import Path

from price_offer.advanced import AdvancedModel
from price_offer.service import add_service_context
from run_enhanced import DEFAULT_DATA, ROOT, load_inputs, save_scores


def main() -> None:
    parser = argparse.ArgumentParser(description='Отдельная модель для диалогов об услугах')
    parser.add_argument('--data', type=Path, default=DEFAULT_DATA)
    parser.add_argument('--output', type=Path, default=ROOT / 'outputs' / 'enhanced')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    inputs = load_inputs(args.data, vertical='Services')
    for data in inputs.values():
        add_service_context(data)
    model = AdvancedModel()
    model.fit(inputs['fit'])
    scores = {split: {'service_rank': model.predict(inputs[split])['context_rank']}
              for split in ('dev', 'val', 'test')}
    save_scores(args.output, 'service_specialist', scores, inputs)


if __name__ == '__main__':
    main()

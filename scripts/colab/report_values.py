#!/usr/bin/env python3
"""Write report_values.tex for one hand-in version of report.tex (the variant switch and submission pointers).

    python scripts/colab/report_values.py --variant t2p_rescue --commit <40-char git SHA> \
        --hf-repo USER/REPO --hf-revision <40-char HF commit> --results-sha256 <sha> \
        --dev-rescue "60.1 / 70.2 / 55.3" --dev-container "..." --container-kaggle 25.9 --container-sub 5959...
    latexmk -pdf report.tex && cp report.pdf submission/report_t2p_rescue.pdf
"""
import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--variant', choices=['t2p_rescue', 't2p_rescue_container'], required=True)
    for key in ['commit', 'hf-repo', 'hf-revision', 'results-sha256', 'dev-rescue', 'dev-container',
                'container-kaggle', 'container-sub']:
        parser.add_argument(f'--{key}', default='(pending)')
    args = parser.parse_args()
    escape = lambda text: text.replace('_', r'\_')
    lines = [r'\containertrue' if args.variant == 't2p_rescue_container' else r'\containerfalse']
    for macro, value in [('CodeCommit', args.commit), ('HFRepo', escape(args.hf_repo)), ('HFRev', args.hf_revision),
                         ('ResultsSHA', args.results_sha256), ('DevRescue', args.dev_rescue),
                         ('DevContainer', args.dev_container), ('ContainerKaggle', args.container_kaggle),
                         ('ContainerSub', args.container_sub)]:
        lines.append(rf'\newcommand{{\{macro}}}{{{value}}}')
    (ROOT / 'report_values.tex').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()

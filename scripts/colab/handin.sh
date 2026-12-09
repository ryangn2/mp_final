#!/usr/bin/env bash
# Stage one hand-in version and build its HF results archive (README section 5), from the repository root:
#   Test previews -> Test result ZIP -> Kaggle receipt -> staging tree (READMEs filled in) -> results.zip.
# The report PDF for the version is taken from submission/report_<method>.pdf when it exists.
#
#   bash scripts/colab/handin.sh t2p_rescue configs/track2_plus/rescue.json 59589714 25.69389
set -euo pipefail
METHOD=$1 CONFIG=$2 SUB=$3 SCORE=$4
DEV="000 001 002" VAL="002 005 008" TEST="000 013 019"
cd "$(dirname "$0")/../.."
OUT=outputs/handin/$METHOD
mkdir -p "$OUT"
for s in $TEST; do
  [ -d "outputs/$METHOD/test_scene_$s/evaluation/prediction_preview" ] || \
    python scripts/student/preview_outputs.py --manifest "outputs/$METHOD/test_scene_$s/evaluation/mesh_manifest.json"
done
[ -f "$OUT/test_results.zip" ] || \
  python scripts/student/package_submission.py --predictions "outputs/$METHOD" --output "$OUT/test_results.zip"
RECEIPT="outputs/kaggle/${METHOD}_receipt.json"
if [ -f "$RECEIPT" ]; then  # kaggle_receipt.py never overwrites; reuse it only if it names this CSV and submission
  python - "$RECEIPT" "outputs/kaggle/${METHOD}_test.csv" "$SUB" <<'EOF'
import hashlib, json, sys
receipt, csv, sub = json.load(open(sys.argv[1])), sys.argv[2], int(sys.argv[3])
digest = hashlib.sha256(open(csv, 'rb').read()).hexdigest()
assert receipt['submission_id'] == sub and receipt['csv_sha256'] == digest, 'existing receipt does not match'
print('receipt reused', sub, digest[:12])
EOF
else
  python scripts/student/kaggle_receipt.py --csv "outputs/kaggle/${METHOD}_test.csv" --submission-id "$SUB" --output "$RECEIPT"
fi
python scripts/colab/stage_submission.py --method "$METHOD" --config "$CONFIG" --csv "outputs/kaggle/${METHOD}_test.csv" \
  --receipt "outputs/kaggle/${METHOD}_receipt.json" --results "$OUT/test_results.zip" \
  --dev $DEV --val $VAL --test $TEST --analysis outputs/diagnostics --out "$OUT/submission"
python - "$OUT/submission" "$METHOD" "$CONFIG" "$SUB" "$SCORE" <<'EOF'
import json, sys
from pathlib import Path
stage, method, config, sub, score = sys.argv[1:]
val = json.loads((Path(stage) / 'evaluation/val_summary.json').read_text())['means']['benchmark']
note = (', with a container check that keeps both boxes of a nested pair when the larger prediction has its own '
        'walls around its contents') if 'container' in method else ''
values = {'{FINAL}': method, '{CONFIG}': config, '{SUB}': sub, '{KAGGLE}': score, '{VAL}': f'{val:.3f}',
          '{CONTAINER_NOTE}': note}
for name in ['README.md', 'code/README.md']:
    path = Path(stage) / name
    text = path.read_text()
    for key, value in values.items():
        text = text.replace(key, value)
    path.write_text(text)
print('README filled:', method, sub, score, f'Val {val:.3f}')
EOF
[ -f "submission/report_$METHOD.pdf" ] && cp "submission/report_$METHOD.pdf" "$OUT/submission/report.pdf"
rm -f "$OUT/results.zip"  # rebuilt from the fresh staging tree
python scripts/student/project_submission.py --submission-dir "$OUT/submission" --netid ryangn2 \
  --prepare-hf-results --output "$OUT/results.zip"
sha256sum "$OUT/results.zip"

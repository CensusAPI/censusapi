# Registration calibration — raw artifacts

How well the 1940 template (`templates/1940/layout.json`) and the per-page
registration in `pipeline/registration.py` actually fit NARA microfilm **T627**,
measured frame by frame rather than asserted.

| File | What it is |
|---|---|
| [`t627-registration.md`](t627-registration.md) | The report. Generated — every number in it is emitted from the JSON below, none hand-entered. |
| `t627-registration.json` | The machine record: per-frame fit parameters, per-rule residuals, every printed-line-number observation, and the environment the run happened in. |

## Why this exists

`docs/phase0.md` §7.9 says "all 18/18 pages registered and cropped correctly",
and the transcription run behind it is real — but that is a sentence, not a
measurement anyone can re-check. This is the
measurement.

## Reproducing it

Needs the ED 53-51 imagery (56 MB, gitignored, reproducible from the committed
manifest), Pillow + numpy, and the `tesseract` binary:

```bash
python3 scripts/fetch_1940_ed.py --state il --ed 53-51     # if data/raw is empty
./.venv/bin/pip install -r pipeline/requirements.txt

./.venv/bin/python scripts/registration_calibration.py \
    --manifest data/manifests/il-53-51.json \
    --json     eval/registration/t627-registration.json \
    --markdown eval/registration/t627-registration.md
```

~80 s for the 18 frames. The exit status is non-zero if any frame fails to
register, so it doubles as a regression check on the template and the
registration code.

Re-rendering the report from the committed record needs none of that — no
imagery, no tesseract, no third-party packages:

```bash
python3 scripts/registration_calibration.py \
    --from-json eval/registration/t627-registration.json \
    --markdown  eval/registration/t627-registration.md
```

`scripts/test_registration_calibration.py` asserts the two committed files stay
in sync, that every measured frame is a T627 frame present in the manifest at
the manifest's own sha256, and that the fit bounds still
hold. **Do not hand-edit either file** — regenerate them.

## What it does not cover

Geometry only, and one roll. Transcription *accuracy* is a separate measurement
(`docs/phase0.md` §7.5); a different roll with heavier film damage may fit
worse. The report's own "Scope and limits" section is the authoritative list.

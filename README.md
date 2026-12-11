# GYRO AI Image Editing Protocol v0.2 (experimental)

**Core invariant: preserving is not generating.**

Generative AI does not edit images: it regenerates them. This protocol lets an AI propose an edit while a deterministic tool guarantees that everything outside the declared area stays pixel-identical.

> The AI proposes. A tool executes. A gate certifies.

This is not an editing tool. It is a demonstration of process governance.

## Files

| File | What it is |
|---|---|
| `GYRO_AI_Image_Editing_Protocol_v0.2_vil.vil` | The protocol, written in VIL: states, gates, invariants. Give it to your AI. |
| `gyro_img_workbench_v0_2.py` | Reference tool: copy check, compose, gates G4/G5, tone calibration, diff map. |
| `GYRO_Test_Planimetria_FROZEN.zip` | Frozen evidence pack of the floor-plan test (see below). |

## How it works

1. **Contract**: declare what must change and what must not.
2. **Mask freeze**: draw the editable area (M) *before* generating. Binary mask, hashed, locked.
3. **Patch**: the AI generates a full image. It is only a *candidate*, never the result.
4. **Compose**: the tool copies the candidate only inside M and restores every other pixel from the original.
5. **Gates**:
   - **G4**: pixels changed inside M > 0 (the edit actually happened)
   - **G5**: pixels changed outside M == 0 (no tolerance)
   - **G6**: human visual review at 100%. G4/G5 PASS never imply G6 PASS.
6. **Evidence freeze**: hashes, reports and verdicts are stored.

## The test: remove a bathtub from a floor plan

One generation (Gemini), no cherry-picking. The same AI output is used in both arms.

| | AI alone | With GYRO |
|---|---|---|
| Pixels changed | 1,037,167 (65.9%) | 12,876 (0.8%) |
| Changed outside the bathtub | **1,024,291** | **0** |
| Output geometry | 1264×848 JPEG | 1536×1024 PNG, as the reference |

Method note: Gemini returned a different size and aspect ratio, so its output was resized (LANCZOS) to the reference geometry before comparison. This accounts for part of the percentage; the redrawn room labels are visible in the diff map.

## Reproduce it

Requires Python 3 with NumPy and Pillow (`pip install numpy pillow`, or `sudo apt install python3-numpy python3-pil` on Debian/Ubuntu).

```bash
unzip GYRO_Test_Planimetria_FROZEN.zip -d test && cd test
python3 ../gyro_img_workbench_v0_2.py compose R.png Candidate.png M.png Ris_check.png
python3 ../gyro_img_workbench_v0_2.py diffmap R.png Candidate.png diff_ai_check.png M.png
python3 ../gyro_img_workbench_v0_2.py diffmap R.png Ris_check.png diff_gyro_check.png M.png
```

Expected: `"G4": "PASS"`, `"G5": "PASS"`, `pixel_cambiati_in_P: 0`, and the counts in the table above. Hashes of every file are in `EVIDENZE.txt`.

Tool output keys are in Italian (`pixel_cambiati` = changed pixels, `fuori_da_M_F` = outside the editable area).

## Workbench commands

```text
copy    ORIGINAL COPY                         L1/L2: byte and pixel identity of a working copy
compose REF CANDIDATE MASK OUT.png [options]  deterministic composition + G4/G5
edit    REF RESULT MASK [BAND]                re-run G4/G5 on an existing result
diffmap REF OTHER OUT.png [MASK [BAND]]       magenta map of every changed pixel
```

Photo options: `--band F --feather-px N` (blend band outside M), `--calib-ring-px K --calib-max T` (tone calibration measured on a read-only ring outside the mask), `--calib-mode field|offset` (offset requires `--calib-spread-warn S`).

## Limits

- Pixel identity holds on the lossless master (PNG), not on a re-compressed JPEG export.
- The candidate must have the reference geometry; alignment is a declared step.
- Visual quality (G6) is human judgment and is not measured by G4/G5.
- Experimental, v0.2. Feedback and failure cases are welcome.

Protocol written in VIL. VIL Core reference: https://doi.org/10.5281/zenodo.18262926

GyroSystem AI

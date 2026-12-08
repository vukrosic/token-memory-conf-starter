# Open questions, most useful first

Run every command from `testbed/`; each run appends one JSON line to `--out` and takes 10-25 s on a laptop CPU. Get the data once first (26 MB of FineWeb GPT-2 tokens): `python3 -I testbed/prepare_data.py` (`./reproduce.sh` does this too). The two base runs on real text at width 64 (no memory, then the k-means token memory; the paper's values are 4.505 and 4.516):

`cd testbed && python3 tm.py --width 64 --tag w64_base --out ../runs/ideas.jsonl && python3 tm.py --width 64 --mem tok --mk 8 --pk 64 --mtemp 10.0 --kmeans 0.05 --tevery 10 --tag w64_km --out ../runs/ideas.jsonl`

The facts task at 6,000 stored facts (grid row `km_tok_N6000`, expected 3.145; drop the memory flags for the no-memory base):

`python3 tm.py --escale 0.05 --facts 6000 --batch 16 --lr 0.11 --elr 0.4 --olr 0.02 --mem tok --mk 8 --pk 64 --mtemp 10.0 --kmeans 0.05 --tag f6000_km --out ../runs/ideas.jsonl`

1. **Fix the text cost at width 64.** The addresses collapse to 12-23 slots on text (the run prints `distinct slots used`). Add `--mconf 1` (each slot scaled by its vote share) or `--mcenter 0.01` (queries centered before k-means) to the `w64_km` command. Re-seeding unused sub-keys alone (`--kreset 20`) did not help: 4.517. Success is a value below the 4.505 of `w64_base` with more than 100 slots used.
2. **Scale the width.** Run the facts command with `--width 32`, `--width 64` and `--width 128`, each with and without the memory flags: does the gain per added parameter shrink as the base model stores more facts itself?
3. **Facts per parameter curve.** Sweep `--facts` over 2000, 4000, 8000, 16000 and `--pk` over 32, 64, 128 (1,024 to 16,384 slots), and fit where the memory stops helping.
4. **Real facts in text.** Entity-relation templates in word-level text, scored on the fact tokens only. This needs a new `--data` option in `tm.py`.
5. **Two-token values.** Store the top 2 voted tokens per slot; check whether the 44% any-slot hit rate (the run prints `memacc ... any`) turns into lower loss. This needs a small change where `tm.py` refreshes the slot tokens.

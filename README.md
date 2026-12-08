<!-- starter-top:start -->
# Token-Valued Memory with K-Means Addresses Stores More Facts per Parameter

**Paper starter** · Memory, facts and context · no GPU needed · reproduce check: 8 runs of about 10 s each on a laptop CPU

![Main result](figs/fig1_main.png)

**Question:** Can a memory layer whose slots hold one token id each, with addresses moved by online k-means, store more facts per added parameter than vector-valued memory?

**Result:** At 6,000 stored facts it lowers loss from 3.557 to 3.243 with 5,120 added parameters, against 3.386 for the best of 5 baselines with 132,096 added parameters.

[Read the paper (PDF)](PAPER.pdf) · [Next experiments](direction/IDEAS.md) · [Closest papers](direction/LITERATURE.md) · [Baselines](baselines/README.md)

## Take this starter

Click **Fork** at the top right. The copy is yours to run, change and write up. [See who else is working on it](https://github.com/vukrosic/token-memory-conf-starter/forks).

## Start in 60 seconds

[![Open in GitHub Codespaces](https://github.com/codespaces/badge.svg)](https://codespaces.new/vukrosic/token-memory-conf-starter?quickstart=1)

This opens the repo in your browser with everything installed. Then run `./reproduce.sh` in the terminal.

On your own computer:

```bash
git clone https://github.com/vukrosic/token-memory-conf-starter
cd token-memory-conf-starter
pip install -r requirements.txt
./reproduce.sh
```

The first run downloads one FineWeb-Edu shard (about 95 MB) once and builds the token files. If the download stops, run it again: it resumes where it stopped.

## Your first experiment

Run every command from `testbed/`; each run appends one JSON line to `--out` and takes 10-25 s on a laptop CPU. Get the data once first (26 MB of FineWeb GPT-2 tokens): `python3 -I testbed/prepare_data.py` (`./reproduce.sh` does this too). The two base runs on real text at width 64 (no memory, then the k-means token memory; the paper's values are 4.505 and 4.516):

`cd testbed && python3 tm.py --width 64 --tag w64_base --out ../runs/ideas.jsonl && python3 tm.py --width 64 --mem tok --mk 8 --pk 64 --mtemp 10.0 --kmeans 0.05 --tevery 10 --tag w64_km --out ../runs/ideas.jsonl`

The facts task at 6,000 stored facts (grid row `km_tok_N6000`, expected 3.145; drop the memory flags for the no-memory base):

`python3 tm.py --escale 0.05 --facts 6000 --batch 16 --lr 0.11 --elr 0.4 --olr 0.02 --mem tok --mk 8 --pk 64 --mtemp 10.0 --kmeans 0.05 --tag f6000_km --out ../runs/ideas.jsonl`

**Fix the text cost at width 64.** The addresses collapse to 12-23 slots on text (the run prints `distinct slots used`). Add `--mconf 1` (each slot scaled by its vote share) or `--mcenter 0.01` (queries centered before k-means) to the `w64_km` command. Re-seeding unused sub-keys alone (`--kreset 20`) did not help: 4.517. Success is a value below the 4.505 of `w64_base` with more than 100 slots used.

Write down which result you expect before you run it. More questions: [direction/IDEAS.md](direction/IDEAS.md).

## Paste this into your AI

```text
I am working on the research starter in this repo: "Token-Valued Memory with K-Means Addresses Stores More Facts per Parameter".
1. Read README.md, PAPER.md, direction/DIRECTION.md and direction/IDEAS.md.
2. Run ./reproduce.sh and check that every run matches its expected result. If one does not, stop and tell me.
3. Explain the main result to me in 3 plain sentences and show the main table.
4. Take question 1 from direction/IDEAS.md. Before running anything, write down which result would support it and which would reject it.
5. Run it on CPU, each run 10 seconds or less. Save the rows to runs/ideas.jsonl. Do not change the settings that grid.jsonl uses.
6. Show me the new numbers next to the paper's numbers in one table, and tell me in one sentence what we learned.
```

## About this starter

<!-- starter-top:end -->
At 6,000 stored facts it lowers loss from 3.557 to 3.243 with 5,120 added parameters, against 3.386 for the best of 5 baselines with 132,096 added parameters.

| Path | What it is |
|---|---|
| `PAPER.md, PAPER.pdf` | Paper source and the paper (two-column ICML preprint). |
| `direction/` | The question and findings (DIRECTION.md), closest papers (LITERATURE.md), next ideas (IDEAS.md). |
| `baselines/` | Published methods to compare against and how they score here. |
| `testbed/` | Training and evaluation code. |
| `runs/` | Every run of the study, one JSON row each. |
| `analysis/` | Scripts that turn runs into the tables and figures. |
| `figs/` | Figures used in the paper. |
| `grid.jsonl, reproduce.sh` | The check protocol: reruns the grid and compares each result with the study's row. |
| `paper/, paper-conf/` | PDF build script and arXiv source. |

## Build the paper

```bash
python3 paper/build_pdf.py "$PWD"
```

<!-- starter-footer:start -->

## Talk to others working on it

- Free AI researcher Discord: https://discord.gg/6AbXGpKTwN
- AI Research School on Skool: https://www.skool.com/become-ai-researcher-2669

<!-- starter-footer:end -->

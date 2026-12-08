# Research direction

- Question (one sentence): Can a memory layer whose slots hold one token id each, with addresses moved by online k-means, store more facts per added parameter than vector-valued memory?
- One-sentence result: At 6,000 stored facts it lowers loss from 3.557 to 3.243 with 5,120 added parameters, against 3.386 for the best of 5 baselines with 132,096 added parameters.
- Findings: 146 runs (29 new, 6 gradient-key runs from the first script version); lowest loss at N = 4,000 / 6,000 / 8,000 against all 5 baselines (gap 0.051 / 0.143 / 0.078); random fixed tokens 3.501 and gradient-trained addresses 3.602 at N = 6,000; slot count best at 4,096; recall accuracy highest at every N; 5th of 6 methods at lr 0.12 (3.414); top slot right for 25% of facts, any of the 8 read slots for 44%.
- Who it is for (one sentence): Anyone adding a memory layer to a small model to store facts with the fewest added parameters.
- What is not shown yet: a fix for the word-level text cost at width 64 (+0.013 loss), widths above 64, real facts in text, a GPU check, sizes above 20M parameters.

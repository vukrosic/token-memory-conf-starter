# Token-Valued Memory with K-Means Addresses Stores More Facts per Parameter

## Abstract

A memory layer whose 4,096 slots each hold one token id, with addresses moved by online k-means instead of gradients, lowers fact-recall loss at 6,000 stored facts from 3.557 to 3.243 while adding 5,120 parameters; the best of 5 baselines reaches 3.386 with 132,096 added parameters. We trained a 2-layer, 57,344-parameter mixture-of-experts model on N random (entity, entity) to value facts and compared the memory against more experts, product-key memory with vector values, the same memory with a tuned learning rate, and vector values on the same k-means addresses, each averaged over 3 learning rates. The closest work, Berges et al. (2024), scaled product-key memory layers with gradient-trained keys and vector values; we add slots whose value costs one integer and one scalar, so the same slot count costs 26 times fewer parameters. Limits: small scale, 57k-191k parameters, 300 steps; on word-level text at width 64 the memory raises loss by 0.013, because the addresses collapse to 12-23 slots.

![](figs/fig1_main.png)

**Figure 1.** K-means token memory has the lowest fact-recall loss at every fact count and the largest gain per added parameter. (a) Validation loss on the stored facts (mean over Muon learning rates 0.10, 0.11, 0.12) against the number of facts N, one curve per method. (b) Loss gain over the 8-expert model at N = 6,000 against the parameters each method adds (log scale). Settings: 2 layers, width 32, 300 steps, batch 16.

## 1 Introduction

Memory layers add many parameters to a language model at little compute: a query picks a few of many slots and reads their values (Lample et al. 2019; Berges et al. 2024). Each slot stores a vector of the model width, so the parameter cost grows with width times slot count, and both keys and values are trained by gradients. When the job is recall of a next token, a slot could store just that token.

We ask: can a memory whose slots hold one token id each, with addresses that follow the queries by online k-means, store more facts per parameter than vector-valued memory? We find:

1. **It stores the most facts at 5,120 added parameters.** At N = 6,000 facts the loss is 3.243, against 3.386 for the best baseline (vector values on the same addresses, +132,096 parameters) and 3.557 for the model without memory; at N = 8,000 it is 4.320 against 4.398 for the best baseline (Section 3.1).
2. **Votes and k-means addresses both matter.** Random fixed tokens on the same addresses give 3.501 at N = 6,000, and gradient-trained addresses give 3.602; with votes and k-means the top slot holds the right token for 25% of facts and one of the 8 slots read holds it for 44% (Section 3.2).
3. **The gain does not carry over to text at width 64.** On word-level text the memory lowers loss by 0.004 at width 32 and raises it by 0.013 at width 64; the addresses collapse to 12-23 slots, and one token wins the vote at 98.6% of positions (Section 3.3).

Who it is for: anyone who adds a memory layer to a small model to store facts and wants the most facts per added parameter.

## 2 Setup

**Task.** N random facts (a, b) to v, with a and b drawn from 128 entity tokens and v from 256 value tokens. Each training sequence holds 21 facts as triplets; loss and accuracy count only the value token. Validation loss is the mean loss on every stored fact, so it measures how many facts the model has memorized.

**Model and optimizers.** A decoder-only transformer with RMSNorm, rotary position embeddings, QK-norm, no biases and an untied output head, 2 layers, width 32, 4 heads. Each MLP is a mixture of 8 SwiGLU experts with top-2 routing (57,344 parameters in all). Muon updates the block matrices; Adam updates the embeddings, the output head and the norm gains. Every run takes 300 steps at batch 16, about 10 s on a laptop CPU.

**K-means token memory.** Product keys over the normalized final residual: 64 by 64 sub-keys give 4,096 slots, and a query reads the top 8 with score scale 10. Each sub-key is an exponential moving average (rate 0.05) of the query halves that pick it first, which is online k-means with no gradient. Each slot holds one token id, the token with the most decayed votes (decay 0.99 per step) for the true next token, weighted by read weight. A read slot adds its scalar alpha times its read weight to that token's logit. Gradients train only the query matrix and one alpha per slot: 5,120 parameters.

**Runs.** 146 runs: 111 from an earlier study with the same code and data, 29 new runs that fill the missing baseline cells, and 6 gradient-key runs from the first version of the script (runs/predecessor/). Every cell is the mean validation loss over Muon learning rates 0.10, 0.11 and 0.12, because the loss can move by 0.4 between neighbouring learning rates. The 8 runs in the reproduction grid match their stored values exactly.

## 3 Results

| Method | Added params | N = 4,000 | N = 6,000 | N = 8,000 |
|---|---|---|---|---|
| 1. MoE, 8 experts, top 2 (Shazeer et al. 2017) | 0 | 1.031 | 3.557 | 4.398 |
| 2. MoE, 16 experts (Fedus et al. 2021) | 49,152 | 0.883 | 3.399 | 4.683 |
| 3. PKM, 4,096 vector slots (Lample et al. 2019) | 134,144 | 0.938 | 3.454 | 4.452 |
| 4. PKM, memory lr 5x (Berges et al. 2024 setup) | 134,144 | 0.963 | 3.411 | 4.551 |
| 5. k-means keys, vector values (Roy et al. 2020) | 132,096 | 0.972 | 3.386 | 4.493 |
| **K-means token memory (ours)** | **5,120** | **0.832** | **3.243** | **4.320** |

**Table 1.** Validation loss on the stored facts, mean over 3 Muon learning rates; lower is better. Added parameters are counted over the 57,344-parameter 8-expert model.

### 3.1 More facts per added parameter

At N = 6,000 the token memory gains 0.314 over the 8-expert model with 5,120 added parameters; 16 experts gain 0.158 with 49,152 and vector-valued memories gain 0.10-0.17 with about 133,000 (Figure 1b). The gap to the best baseline is 0.051 at N = 4,000, 0.143 at 6,000 and 0.078 at 8,000. Raising the PKM memory learning rate further hurts: memory lr 0.3 gives 3.827 at N = 6,000.

### 3.2 What makes it work

At N = 6,000: random fixed tokens on the same k-means addresses give 3.501, gradient-trained addresses give 3.602, and starting alpha at 0 gives 3.667, worse than the model without memory at 3.557 (Figure 2a). The slot count has an inside optimum: 1,024 slots give 3.408, 4,096 give 3.243 and 9,216 give 3.347. At N = 4,000 random fixed tokens are slightly better (0.814 against 0.832), so the votes help only once the facts exceed what the rest of the model stores. A token id costs one integer and one scalar, against 32 numbers for a vector value; addresses that follow the queries keep each fact on the same slots, so its votes settle.

### 3.3 Word-level text

On word-level FineWeb with a 4,000-word vocabulary, at width 32 the memory moves loss from 4.5609 to 4.5567. At width 64 it raises loss from 4.5041 to 4.5172 (mean of two runs each). The k-means addresses collapse to 12-23 of the 4,096 slots, and a vote in a broad cluster picks the most frequent target, so the memory acts as a near-constant logit bias. Fixes that remove the text cost (alpha at 0, a learned gate, re-seeding unused sub-keys) also remove most of the facts gain. Text runs take 30-70 s, so they are not in the reproduction grid.

### 3.4 Votes matter once the facts overflow the model

![](figs/fig2_parts.png)

**Figure 2.** (a) Each part of the memory at N = 6,000: bar is the mean over 3 Muon learning rates, dots are the single runs. (b) Loss gain over the model without memory for voted tokens and for random fixed tokens on the same k-means addresses.

Random fixed tokens on k-means addresses gain 0.217 at N = 4,000, slightly more than voted tokens (0.199). At N = 6,000 their gain falls to 0.057 while voted tokens gain 0.315, and at N = 8,000 the gains are 0.008 and 0.078 (Figure 2b). At 4,000 facts the experts store most facts on their own, and a fixed random token per slot works as extra addressable capacity. Past that point the slots must hold the right token, and only the votes put it there. The single runs in Figure 2a also show why every cell is a 3-lr mean: gradient-trained keys range from 3.229 to 3.978, a spread of 0.75 across a 0.02 change in learning rate.

### 3.5 Recall accuracy and learning-rate spread

![](figs/fig3_recall_lr.png)

**Figure 3.** (a) Fraction of facts whose value token is the top-1 prediction, mean over 3 learning rates. (b) Validation loss at each learning rate at N = 6,000; the token memory is the thick green line.

The memory recalls the most facts at every N: 0.822, 0.309 and 0.119 against 0.810, 0.271 and 0.102 for the best baseline at each N (Figure 3a). The accuracy gaps are 1.2 to 3.8 points, so most of the loss gain in Table 1 likely comes from more probability on the right token rather than from more facts recalled. Figure 3b shows the limit of the 3-lr mean. The memory has the lowest loss at lr 0.10 and 0.11 (3.170 and 3.145), but at lr 0.12 it gives 3.414, behind PKM (3.159), the model without memory (3.289), k-means vector values (3.373) and PKM with memory lr x5 (3.300). Its spread across the three rates is 0.269, against 0.033 for k-means vector values and 0.630 for PKM. A finer learning-rate grid, and a check of whether the bad lr 0.12 run comes from the vote decay or the Muon step, would show whether the memory narrows the usable learning-rate range.

## 4 Related work

**Closest.** Berges et al. (2024) scaled product-key memory layers, with gradient-trained keys and vector values, to large language models. The gap this paper takes: slots that hold one token id each and addresses moved by online k-means, which cut the memory's parameter cost by the model width.

**Others.** Lample et al. 2019: product-key memory. Roy et al. 2020: online k-means clusters for routing attention. Khandelwal et al. 2020, kNN-LM: stores every (hidden state, next token) pair of a frozen encoder. Geva et al. 2021: feed-forward layers read as key-value memories. Zhao and Jones 2026: fast-weight product-key memory.

## 5 Limits and open questions

All runs are small scale: 57k-191k parameters, 300 steps, one synthetic facts task, one laptop CPU. The memory raises word-level text loss at width 64, and that cost may grow with width. No run above 20M parameters and no GPU check. Open questions are in direction/IDEAS.md.

## References

- Berges, V.-P., Oguz, B., Haziza, D., Yih, W., Zettlemoyer, L., and Ghosh, G. Memory layers at scale. arXiv:2412.09764, 2024.
- Fedus, W., Zoph, B., and Shazeer, N. Switch transformers: Scaling to trillion parameter models with simple and efficient sparsity. arXiv:2101.03961, 2021.
- Geva, M., Schuster, R., Berant, J., and Levy, O. Transformer feed-forward layers are key-value memories. EMNLP 2021.
- Jordan, K., Jin, Y., Boza, V., You, J., Cesista, F., Newhouse, L., and Bernstein, J. Muon: An optimizer for hidden layers in neural networks. 2024.
- Khandelwal, U., Levy, O., Jurafsky, D., Zettlemoyer, L., and Lewis, M. Generalization through memorization: Nearest neighbor language models. ICLR 2020.
- Lample, G., Sablayrolles, A., Ranzato, M., Denoyer, L., and Jégou, H. Large memory layers with product keys. arXiv:1907.05242, 2019.
- Roy, A., Saffar, M., Vaswani, A., and Grangier, D. Efficient content-based sparse attention with routing transformers. arXiv:2003.05997, 2020.
- Shazeer, N., Mirhoseini, A., Maziarz, K., Davis, A., Le, Q., Hinton, G., and Dean, J. Outrageously large neural networks: The sparsely-gated mixture-of-experts layer. arXiv:1701.06538, 2017.
- Zhao and Jones. Fast-weight product key memory. arXiv:2601.00671, 2026.

# Closest published work

Closest paper: Berges et al. 2024, arXiv 2412.09764: scaled product-key memory layers with gradient-trained keys and vector values in large language models.

Gap this starter takes: slots that hold one token id each, with addresses moved by online k-means instead of gradients, so a slot costs one integer and one scalar instead of a width-sized vector. Also checked: Lample et al. 2019 (1907.05242), UltraMem (2411.12364), Zhao and Jones 2026 fast-weight PKM (2601.00671), Routing Transformer (2003.05997), kNN-LM, Geva et al. 2021; none uses token-valued slots with k-means addresses.

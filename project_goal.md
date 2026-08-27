## **Background**

The paper *[Language Modeling is Compression](https://arxiv.org/pdf/2309.10668)* shows that predictive modeling and lossless compression are mathematically equivalent via Shannon’s source coding theorem. Using arithmetic coding, large language models (LLMs) such as Chinchilla and Llama 2 can act as  **general-purpose compressors** , achieving strong performance across text, image, and audio, often surpassing domain-specific compressors in raw compression rate. The compression perspective also reveals insights on scaling laws, model size vs. dataset size tradeoffs, and tokenization as a form of pre-compression.

## **Project Description**

This project aims to build a unified framework for evaluating and improving foundation models using compression-based analysis.

1. **Benchmark LLMs as Compressors: **Convert LLMs into lossless compressors via arithmetic coding and evaluate them on standardized datasets (enwik9, ImageNet patches, LibriSpeech), measuring raw and adjusted compression rates to assess generalization and in-context learning capabilities.
2. **Analyze Scaling Laws via Compression: **Reproduce and extend findings that adjusted compression deteriorates beyond an optimal model size determined by dataset size. Study how model scaling interacts with compression efficiency and identify optimal parameter–data regimes.
3. **Investigate Tokenization as Pre-Compression: **Evaluate how tokenization schemes (ASCII, BPE, varying vocabulary sizes) affect compression performance, following evidence that larger vocabularies shorten sequences but increase prediction difficulty.

## **Deliverables**

1. **Compression Benchmarking Toolkit** : Arithmetic-coding wrappers for LLMs + evaluation scripts.
2. **Experimental Report** : Compression results across modalities, scaling-law analysis, and tokenization comparisons.
3. **Visualization Suite** : Plots of in-context compression behavior and qualitative samples generated via compressor-based predictors (e.g., image continuations).
4. **Final Paper** summarizing findings and proposing best practices for compression-based model assessment.

## Project references

* Language Modeling is Compression, https://arxiv.org/pdf/2309.10668
* David J. C. MacKay. Information theory, inference, and learning algorithms. Cambridge University Press, 2003.
* Ashish Vaswani, Noam Shazeer, Niki Parmar, Jakob Uszkoreit, Llion Jones, Aidan N. Gomez, Lukasz Kaiser, and Illia Polosukhin. Attention is all you need. In NIPS, 2017.

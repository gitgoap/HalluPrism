# HalluPrism

This repository contains the code and experiments for our paper:

**HalluPrism: When Multimodal Uncertainty Should Diagnose, Not Decide**

Accepted to **Findings of EMNLP 2026**.

HalluPrism studies uncertainty in multimodal large language models through three behavioral signals:

- **V**: visual-perturbation sensitivity
- **L**: image-removal confidence retention
- **A**: grounding/relation-probe instability

Instead of treating these signals as independent causal sources, we use them together as a **Perturbation-Response Signature**. Our experiments show that this signature can help diagnose different failure behaviors, while directly compressing it into a single abstention score is not always beneficial.

The repository includes the main experimental pipeline, analysis code, identifiability/interventional-entanglement experiments, perturbation-sensitivity controls, and routing experiments used in the paper.

Human-audit results are reported in the paper. Row-level annotator data and adjudication files are not included in this repository.

## Paper

**HalluPrism: When Multimodal Uncertainty Should Diagnose, Not Decide**  
*Findings of EMNLP 2026*

[Paper link](https://aclanthology.org/2026.findings-emnlp.1844/)

## Citation
```
@inproceedings{prakash-etal-2026-halluprism,
    title = "{H}allu{P}rism: When Multimodal Uncertainty Should Diagnose, Not Decide",
    author = "Prakash, Aman  and
      Dasgupta, Sourish  and
      Chakraborty, Tanmoy",
    editor = "Lee, Hung-Yi  and
      Dev, Sunipa  and
      Li, Jessy  and
      Elliott, Desmond",
    booktitle = "Findings of the {A}ssociation for {C}omputational {L}inguistics: {EMNLP} 2026",
    month = oct,
    year = "2026",
    address = "Budapest, Hungary",
    publisher = "Association for Computational Linguistics",
    url = "https://aclanthology.org/2026.findings-emnlp.1844/",
    doi = "10.18653/2026.findings-emnlp.1844",
    pages = "39363--39403",
    ISBN = "979-8-89176-462-0",
    abstract = "Multimodal Large Language Models (MLLMs) can assign similar confidence to answers that fail for different reasons. We propose HalluPrism, a behavioral diagnostic that re-runs an answer after visual degradation, blank-image replacement, and grounding or relation checks. These targeted probes yield a signature over visual-perturbation sensitivity (V), image-removal confidence retention (L), and grounding/relation-probe instability (A). Across 58K+ examples from four benchmarks and four MLLMs, image-removal confidence retention is most prevalent, while grounding/relation-probe instability better separates failure families. Only 18 of 48 source-target checks are diagonally aligned, so the coordinates should be interpreted jointly rather than as independent causal sources. With the dataset fixed, the joint signature improves failure-family AUROC from 0.634 to 0.769 on HallusionBench and from 0.707 to 0.817 on VizWiz, with smaller gains on POPE and VSR. In pooled XGBoost analysis, AUROC rises from 0.78 with scalar confidence to 0.95 with (V, L, A) and 0.97 when confidence is added. The same signature does not automatically improve correctness ranking. The three tested direct scalarizations can harm it. These results show that multimodal uncertainty should characterize failure structure before it is used to decide whether to abstain or correct."
}
```

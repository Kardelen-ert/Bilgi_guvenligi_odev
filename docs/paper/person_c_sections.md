# Paper draft — Person C sections (Title, Abstract, Index Terms, I. Introduction, II. Related Work, Results bullets)

> Draft for the shared IEEE Word file. Target length: Abstract ≈ 0.25 page, Introduction ≈ 0.4 page,
> Related Work ≈ 0.35 page. Reference numbers follow first appearance in *these* sections; renumber
> after merging with the other sections. Each reference carries a note saying against which record its
> details were checked (Crossref, DBLP, JMLR, PMLR, IEEE, CiNii or arXiv, on 2026-12-08). Two points are
> still open and marked `citation-needed` in the list: the venue of [5] and the article number of [12].
> Remove the notes when pasting into the Word template.
> Result numbers come from `docs/tabllm_contribution.md` (5 seeds, test set). M2–M4 are the files in
> `results/<dataset>/M{2,3,4}/`. The M1 numbers are Person C's same-environment re-run with `fusion.py`
> (`results/_c_m1_rerun/`); if Person B re-runs M1 after the merge, replace them with B's final values
> (B's committed M1, produced with the fallback fusion: F1 14.40 / AUC 63.96 on VeReMi, F1 7.03 /
> AUC 64.32 on ToN-IoT, i.e. the same level and the same conclusion).

---

## Title (proposal)

Adding a TabLLM-Inspired Language Representation to an Adaptive Collaborative Intrusion Detection System: A Reproduction and Ablation Study on VeReMi and ToN-IoT

## Abstract

Intrusion detection for vehicular and IoT networks must cope with heterogeneous records that mix
kinematic measurements, protocol fields and free-text attributes. A-CIDS [1] addresses this by fusing
a RoBERTa text embedding and a temporal convolutional network (TCN) embedding, reducing them with
UMAP and a variational autoencoder, and detecting anomalies with a fine-grained extended isolation
forest (FEIF). We reproduce this pipeline and extend it with a third, TabLLM-inspired branch: each row
is serialized as "The ⟨column⟩ is ⟨value⟩." and encoded with the FLAN-T5-base encoder; we use the
attention-masked mean of the last-layer hidden states (768-d) as the TabLLM embedding. Branches are
z-scored on the training split only and concatenated; the downstream pipeline and its hyper-parameters
are kept identical across four configurations (M1: RoBERTa+TCN, M2: RoBERTa+TabLLM, M3: TCN+TabLLM,
M4: all three). Experiments on subsamples of VeReMi Extension (ConstPos) and ToN-IoT use five seeds with
fixed stratified splits, and the paper's anomaly threshold θ = μ + 2σ, with a validation-selected
threshold reported separately. No configuration approaches the performance reported in [1]: with the
paper threshold, M1 reaches an F1 of 14.1% (AUC 60.0%) on VeReMi and 6.5% (AUC 62.3%) on ToN-IoT.
Adding the TabLLM branch does not help: M4 lowers the AUC by 5.1 and 15.2 percentage points relative to
M1, in all five seeds on both datasets, although a supervised linear probe shows that the TabLLM
embedding does encode attack information (test AUC 77.8% and 99.98%). The study documents a
leakage-free reproduction protocol and shows that label-relevant information in a language-model view
of tabular records is not automatically usable by an unsupervised, isolation-based detector.

**Index Terms** — intrusion detection, vehicular networks, IoT security, anomaly detection, feature
fusion, large language models, tabular data.

## I. Introduction

Connected vehicles and IoT devices exchange large volumes of messages whose integrity is safety-critical:
a vehicle that broadcasts falsified positions can mislead cooperative applications, and compromised IoT
devices can be recruited for scanning, denial-of-service or ransomware campaigns. Intrusion detection
systems (IDS) for these settings face data that are heterogeneous by nature. A single record may contain
continuous kinematic or traffic-volume measurements, categorical protocol states and short textual
fields such as DNS queries or HTTP user agents, and its meaning often depends on the sender's recent
history. Hand-crafted features cover only part of this structure, while labelled attacks are scarce and
change over time, which favours unsupervised anomaly detection.

A-CIDS [1] tackles this heterogeneity with representation fusion: a pretrained RoBERTa encoder [2]
embeds textual log content, a TCN [3] embeds the temporal behaviour of each vehicle, and the fused
representation is compressed by UMAP [4] and a variational autoencoder [5] before an extended isolation
forest [6], [7] scores anomalies. Two aspects of this design motivate our study. First, neither branch
reads the record as a whole: RoBERTa sees textual or categorical fields, and the TCN sees a short window
of numeric features. Second, the reported results are close to perfect, yet the implementation details
needed to reproduce them (data subsets, projection dimension, fusion normalisation) are not fully
specified.

Large language models offer a third view of a record. TabLLM [8] showed that serializing a table row
into natural-language sentences lets a language model exploit column semantics, and that this works well
in few-shot classification. We adopt only the representation side of this idea: each row is turned into
sentences of the form "The ⟨column⟩ is ⟨value⟩." with human-readable column names and encoded by the
frozen FLAN-T5-base encoder [9], [10]. No decoder, prompt-based classification or fine-tuning is used,
so the embedding remains label-free and fits the unsupervised A-CIDS pipeline.

The contributions of this work are:
1. A reproduction of the A-CIDS pipeline on VeReMi Extension [11] and ToN-IoT [12] with a documented,
   leakage-free protocol: shared stratified splits for five seeds, train-only fitting of every learned
   component, and identity, label and attack-type columns excluded from all branches.
2. A TabLLM-inspired embedding branch and a per-branch train-only standardisation and concatenation
   step that plugs into the existing pipeline without changing its hyper-parameters.
3. An ablation over four branch combinations (M1–M4), evaluated with the paper's threshold and with a
   validation-selected threshold, which separates the contribution of the TabLLM branch from that of the
   other branches.

## II. Related Work

**A-CIDS and fusion-based vehicular IDS.** Frimpong et al. [1] propose an adaptive collaborative IDS
for vehicular fog computing that fuses RoBERTa and TCN embeddings, reduces them with UMAP and a VAE, and
detects intrusions with a fine-grained extended isolation forest, reporting F1 scores above 99% on
VeReMi and ToN-IoT. Their collaborative fog-node protocol is outside the scope of our study; we focus on
the feature-extraction and detection pipeline.

**Pretrained text encoders.** RoBERTa [2] is a BERT-style transformer encoder trained with an optimised
masked-language-modelling recipe; mean-pooled hidden states of such encoders are widely used as
general-purpose sentence representations. In A-CIDS it embeds log text; in our reproduction it embeds the
raw VeReMi message line and the categorical/textual ToN-IoT fields.

**Temporal convolutional networks.** Bai et al. [3] showed that causal, dilated 1-D convolutions with
residual connections match or outperform recurrent networks on many sequence tasks while training in
parallel. Causality matters for IDS: an embedding for a message must depend only on that sender's past
messages.

**Language models for tabular data.** TabLLM [8] serializes rows into text (e.g., "The ⟨column⟩ is
⟨value⟩.") and classifies them with T0-style instruction-tuned models, fine-tuned in the few-shot regime.
FLAN-T5 [9] is an instruction-tuned version of the T5 encoder–decoder [10]. Our branch differs from
TabLLM in that it uses only the frozen FLAN-T5 encoder as a feature extractor, with attention-masked mean
pooling, and leaves detection to the unsupervised A-CIDS pipeline.

**Unsupervised detectors and datasets.** Isolation forest [6] isolates anomalies with random
axis-parallel splits; the extended variant [7] uses random hyperplanes to remove axis bias. VeReMi
Extension [11] provides simulated V2X traces with labelled misbehaviour (we use the constant-position
attack), and ToN-IoT [12] provides network flows from an IoT/IIoT testbed with nine attack types.

## Results: contribution of the TabLLM branch (bullets for Section IV)

All values are test-set means ± standard deviation over five seeds; differences are paired by seed and
given in percentage points (pp). M4 vs. M1 is the only comparison that isolates the TabLLM branch; in
M4 vs. M2 and M4 vs. M3 the branch that changes is the TCN and RoBERTa, respectively.

- **Adding the TabLLM branch did not improve detection.** With the paper threshold (θ = μ + 2σ), M4
  compared with M1 changed F1 by −1.46 ± 1.11 pp on VeReMi (14.13 → 12.68%) and by −4.09 ± 3.71 pp on
  ToN-IoT (6.52 → 2.43%), and AUC by −5.08 ± 4.23 pp (60.01 → 54.93%) and −15.21 ± 4.71 pp
  (62.32 → 47.11%). M4 had the lower AUC in all five seeds on both datasets; precision fell by 10.6 and
  27.6 pp while the false-positive rate rose by 1.1 and 2.9 pp.
- **The usable signal comes from the TCN branch.** M2, the only configuration without the TCN, was the
  weakest (AUC 51.30 ± 0.50% on VeReMi, 42.17 ± 2.66% on ToN-IoT). Adding the TCN to RoBERTa+TabLLM
  (M4 vs. M2) raised F1 by 3.87 ± 1.28 pp and AUC by 3.63 ± 1.13 pp on VeReMi (5/5 seeds) and AUC by
  4.94 ± 3.49 pp on ToN-IoT (4/5 seeds), whereas adding RoBERTa to TCN+TabLLM (M4 vs. M3) had no
  consistent effect (ΔF1 +0.86 ± 3.22 pp and −1.61 ± 1.55 pp). The TCN is trained with the training
  labels, whereas the RoBERTa and TabLLM embeddings are label-free, so this asymmetry must be kept in
  mind.
- **On ToN-IoT the TabLLM configurations rank attacks below benign traffic.** M2, M3 and M4 all have an
  AUC below 50% (42.2–47.1%), i.e. attack flows receive lower anomaly scores than benign flows. A
  label-free diagnostic agrees: in the standardised TabLLM space, ToN-IoT attack rows lie closer to the
  training centroid than benign rows (AUC of the distance-to-centroid score 33.2%, seed 0), which
  contradicts the "few and different" assumption of isolation-based detectors.
- **The information is present in the embedding but is not exploited.** A logistic-regression probe
  trained on the training split of the TabLLM embedding reaches a test AUC of 77.8% (VeReMi) and 99.98%
  (ToN-IoT) for seed 0. This is a supervised diagnostic and is not comparable with the unsupervised
  results; it shows that the weak M2–M4 results are not caused by an uninformative or misaligned
  embedding.

Supporting points (use if space allows):

- **Validation-selected threshold.** For the TabLLM configurations the threshold that maximises F1 on
  the validation split flags almost every row (recall 92.8–98.6%, FPR 81.6–97.7%). The resulting F1
  (45.1–46.8% on VeReMi, 41.1–43.2% on ToN-IoT) is close to that of a detector that flags all rows
  (45.2% and 38.7%, from the attack rates 29.2% and 24.0%), so it does not indicate detection ability;
  AUC and the paper-threshold row are the informative results.
- **Possible explanation (not tested).** After per-dimension standardisation every dimension has unit
  variance, so a branch's share of the fused vector grows with its width: adding the 768-d TabLLM block
  lowers the share of the 32-d TCN block from 32/800 to 32/1568. In line with this, the
  distance-to-centroid AUC on VeReMi (seed 0) is 85.5% for the TCN alone, 56.5% for the M1 fusion and
  54.6% for the M4 fusion. Confirming this would require a branch-weighting experiment, which we did not
  run because it would change the protocol.
- **Cost.** TabLLM embeddings are extracted once per dataset: 32.8 min for 100,000 VeReMi rows
  (≈ 19.7 ms/row) and ≈ 41 min for 65,790 ToN-IoT rows (≈ 37 ms/row) on an RTX 3050 Laptop GPU (4 GB).
  Pipeline inference (embeddings excluded) takes 0.51 ms/sample for M1 and 1.18 ms/sample for M4 on
  VeReMi, and 0.41 vs. 0.43 ms/sample on ToN-IoT.
- **Reproduction gap.** None of the four configurations approaches the F1 > 99% reported in [1]; the gap
  is already present in M1 and is therefore not specific to the TabLLM extension.

## References (IEEE style; renumber after merging)

[1] S. A. Frimpong, M. Han, W. Zheng, and I. J. Chowdhury, "An adaptive collaborative intrusion detection
system for vehicular fog computing networks," *Eng. Appl. Artif. Intell.*, vol. 158, Art. no. 111563,
Oct. 2025, doi: 10.1016/j.engappai.2025.111563. (verified: Crossref record of the DOI)

[2] Y. Liu *et al.*, "RoBERTa: A robustly optimized BERT pretraining approach," arXiv:1907.11692, 2019.
(verified: arXiv record)

[3] S. Bai, J. Z. Kolter, and V. Koltun, "An empirical evaluation of generic convolutional and recurrent
networks for sequence modeling," arXiv:1803.01271, 2018. (verified: arXiv record)

[4] L. McInnes, J. Healy, and J. Melville, "UMAP: Uniform manifold approximation and projection for
dimension reduction," arXiv:1802.03426, 2018. (verified: arXiv record)

[5] D. P. Kingma and M. Welling, "Auto-encoding variational Bayes," in *Proc. ICLR*, 2014,
arXiv:1312.6114. (title, authors and arXiv number verified: arXiv record, submitted Dec. 2013;
citation-needed for the venue: "ICLR 2014" is not shown on the arXiv record, so either confirm it or
cite the arXiv preprint only)

[6] F. T. Liu, K. M. Ting, and Z.-H. Zhou, "Isolation forest," in *Proc. 8th IEEE Int. Conf. Data Mining
(ICDM)*, Pisa, Italy, 2008, pp. 413–422, doi: 10.1109/ICDM.2008.17. (verified: IEEE metadata record)

[7] S. Hariri, M. Carrasco Kind, and R. J. Brunner, "Extended isolation forest," *IEEE Trans. Knowl. Data
Eng.*, vol. 33, no. 4, pp. 1479–1489, 2021, doi: 10.1109/TKDE.2019.2947676. (verified: DBLP)

[8] S. Hegselmann, A. Buendia, H. Lang, M. Agrawal, X. Jiang, and D. Sontag, "TabLLM: Few-shot
classification of tabular data with large language models," in *Proc. AISTATS*, PMLR vol. 206,
pp. 5549–5581, 2023. (verified: proceedings.mlr.press/v206/hegselmann23a)

[9] H. W. Chung *et al.*, "Scaling instruction-finetuned language models," *J. Mach. Learn. Res.*,
vol. 25, no. 70, pp. 1–53, 2024. (verified: jmlr.org/papers/v25/23-0870.html; preprint arXiv:2210.11416)

[10] C. Raffel *et al.*, "Exploring the limits of transfer learning with a unified text-to-text
transformer," *J. Mach. Learn. Res.*, vol. 21, no. 140, pp. 1–67, 2020.
(verified: jmlr.org/papers/v21/20-074.html)

[11] J. Kamel, M. Wolf, R. W. van der Heijden, A. Kaiser, P. Urien, and F. Kargl, "VeReMi Extension: A
dataset for comparable evaluation of misbehavior detection in VANETs," in *Proc. IEEE ICC*, 2020,
doi: 10.1109/ICC40277.2020.9149132. (verified)

[12] N. Moustafa, "A new distributed architecture for evaluating AI-based security systems at the edge:
Network TON_IoT datasets," *Sustain. Cities Soc.*, vol. 72, Sep. 2021, Art. no. 102994.
(citation-needed for the article number: 102994 matches the CiNii record, but the UNSW dataset page
prints 103041, so check the publisher page once before submission)

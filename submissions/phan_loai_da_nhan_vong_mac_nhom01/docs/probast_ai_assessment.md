# PROBAST+AI Self-Assessment



**Study title:** Multi-label Classification of Retinal Diseases from Fundus Images with Clinical Data



**Dataset:** OIA-ODIR (ODIR-5K)



**Study objective:** Development and evaluation of machine learning models for multi-label retinal disease classification using fundus images and available clinical information.



**Assessment type:** Preliminary self-assessment based on the current project report and available methodological information.



> **Important note:** This assessment is preliminary. Judgments must be updated after checking the complete source code, dataset processing pipeline, experimental records, and final manuscript. An "Unclear" judgment means that available evidence is insufficient; it does not automatically mean that the study has a high risk of bias.



## 1. Domain 1 - Participants and Data Sources



| Assessment question | Preliminary judgment | Rationale |

|---|---|---|

| Were the data sources appropriate for the research question? | Yes | OIA-ODIR is a retinal fundus image dataset designed for ophthalmic disease classification research. |

| Were the participants or records representative of the intended population? | Unclear | The dataset contains records from multiple sources, but the representativeness of the intended clinical population requires further examination. |

| Were inclusion and exclusion criteria clearly defined? | Yes, provisionally | The project reports excluding 8 training records associated with non-fundus image terms. The implementation should be checked. |

| Were data exclusions appropriately handled? | Unclear | The effect of exclusions on the patient distribution and disease-label prevalence has not been fully assessed. |

| Was the data source and collection process sufficiently described? | Unclear | More information about acquisition sites, imaging devices, and patient recruitment is needed. |



**Preliminary domain judgment**



\- Risk of Bias: Unclear.

\- Applicability concern: Unclear.



**Justification:** The dataset is relevant to retinal disease classification. However, the representativeness of the dataset, acquisition procedures, and potential selection bias require further verification.



## 2. Domain 2 - Predictors



| Assessment question | Preliminary judgment | Rationale |

|---|---|---|

| Were predictors clearly defined? | Yes, provisionally | The project uses retinal fundus images and available clinical information. |

| Were predictors measured consistently across records? | Unclear | Image acquisition conditions and clinical data collection may vary across sources. |

| Were predictors available at the intended time of prediction? | Unclear | The intended prediction setting and availability of each clinical variable need to be explicitly described. |

| Were predictor preprocessing procedures appropriate? | Yes, provisionally | The project reports image cropping, square padding, resizing, normalization, and training augmentation. |

| Were predictor transformations performed without inappropriate information leakage? | Unclear | The complete preprocessing and data-splitting pipeline must be inspected to rule out leakage. |



**Preliminary domain judgment**



\- Risk of Bias: Unclear.

\- Applicability concern: Unclear.



**Justification:** Image preprocessing is documented, but predictor consistency, clinical variable handling, and the timing of predictor availability require further clarification. The preprocessing pipeline should also be checked to ensure that information from evaluation data was not used during model development.



## 3. Domain 3 - Outcome



| Assessment question | Preliminary judgment | Rationale |

|---|---|---|

| Was the outcome clearly defined? | Yes | The task uses eight patient-level disease labels: N, D, G, C, A, H, M, and O. |

| Was the outcome determined using an appropriate method? | Unclear | The dataset provides diagnostic labels and keywords, but the reference standard and diagnostic confirmation procedures need further verification. |

| Were outcome assessments made consistently? | Unclear | The consistency of diagnostic labeling across patients and data sources has not been fully established. |

| Were predictors excluded from outcome determination where necessary? | Unclear | The relationship between clinical metadata, diagnostic keywords, and patient-level labels should be checked for possible information leakage. |

| Was the outcome definition appropriate for the intended prediction task? | Yes, provisionally | Multi-label classification is consistent with the presence of multiple disease labels per patient. |



**Preliminary domain judgment**



\- Risk of Bias: Unclear.

\- Applicability concern: Unclear.



**Justification:** The eight-label multi-label outcome is appropriate for the research objective. However, label reliability, diagnostic reference standards, and possible overlap between input metadata and target labels require further investigation.



## 4. Domain 4 - Analysis



| Assessment question | Preliminary judgment | Rationale |

|---|---|---|

| Was the sample size appropriate for model development? | Unclear | The dataset contains 5,000 patients, but effective sample sizes for individual labels, especially rare labels, must be examined. |

| Were missing data handled appropriately? | Unclear | The handling of missing clinical variables and incomplete records needs to be documented. |

| Were data partitions independent at the patient level? | Yes, provisionally | The project reports patient-level three-fold iterative multi-label stratification. The implementation should be checked for patient overlap. |

| Was model development conducted without using evaluation data? | Unclear | The independence of Off-site and On-site evaluation data from model selection and tuning must be verified. |

| Were model tuning and validation procedures appropriate? | Unclear | Hyperparameter selection, validation use, and model selection procedures require detailed documentation. |

| Were performance measures appropriate for multi-label classification? | Yes, provisionally | The project reports multi-label classification evaluation. Per-label and aggregate metrics should be checked in the final results. |

| Was model performance reported with appropriate uncertainty estimates? | Unclear | Confidence intervals and their calculation procedures must be verified in the final report. |

| Were class imbalance and model overfitting considered? | Yes, provisionally | The project discusses label imbalance and reports regularization and validation procedures. Their effectiveness still needs verification. |

| Was the final model evaluation performed appropriately? | Unclear | The complete evaluation protocol, including threshold selection and external evaluation, needs to be checked. |



**Preliminary domain judgment**



\- Risk of Bias: Unclear.

\- Applicability concern: Not applicable as a separate analysis-domain judgment.



**Justification:** The project describes patient-level splitting and model evaluation. Nevertheless, data independence, missing-data handling, tuning procedures, threshold selection, and rare-label performance need further verification before a reliable overall judgment can be made.



## 5. Overall Assessment



| Assessment component | Preliminary judgment |

|---|---|

| Domain 1 â€“ Participants and Data Sources | Unclear |

| Domain 2 â€“ Predictors | Unclear |

| Domain 3 â€“ Outcome | Unclear |

| Domain 4 â€“ Analysis | Unclear |

| Overall Risk of Bias | Unclear |

| Overall Applicability Concern | Unclear |



**Overall interpretation**



The study addresses a relevant ophthalmic machine learning task and uses a dataset containing patient-level retinal images and disease labels. The reported methodology includes image preprocessing, patient-level data splitting, multi-label classification, and model evaluation.



However, the available information is not sufficient to conclude that the study has a low risk of bias or low applicability concerns. Important issues remain to be verified, including patient-level independence across all partitions, outcome-label reliability, predictor leakage, missing-data handling, model tuning, and the representativeness of the dataset.



The overall assessment should therefore remain **Unclear** until these issues are checked against the complete implementation and experimental records.



## 6. Recommended Actions



\- \[ ] Verify that no patient appears in more than one data partition.

\- \[ ] Verify that Off-site and On-site data were not used for model selection or hyperparameter tuning.

\- \[ ] Document the handling of missing age, gender, and other clinical variables.

\- \[ ] Check whether diagnostic keywords or other target-derived information are included in model inputs.

\- \[ ] Document the source and reliability of the eight disease labels.

\- \[ ] Report the number of positive cases for each label in every evaluation subset.

\- \[ ] Verify threshold selection and ensure thresholds were not optimized on the final test sets.

\- \[ ] Document all model selection and hyperparameter tuning procedures.

\- \[ ] Verify the calculation of confidence intervals and multi-label evaluation metrics.

\- \[ ] Discuss dataset representativeness, image quality variation, and class imbalance.



## 7. Scope and Limitations of This Assessment



This document is an academic self-assessment intended to identify potential methodological weaknesses in the current research project. It is not an independent formal appraisal, clinical validation, or certification of model safety.



The assessment should be revised whenever additional evidence becomes available from the dataset documentation, source code, training logs, and final manuscript.



**Framework:** PROBAST+AI â€“ Prediction model Risk Of Bias ASsessment Tool for prediction models developed using regression or artificial intelligence methods.

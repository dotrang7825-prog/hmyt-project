# Datasheet for OIA-ODIR (ODIR-5K)



## 1. Dataset Overview



| Field | Description |

|---|---|

| Dataset name | OIA-ODIR / ODIR-5K |

| Dataset type | Retinal fundus image dataset |

| Main task | Multi-label ophthalmic disease classification |

| Prediction level | Patient-level |

| Total patients | 5,000 |

| Total images | 10,000 |

| Image modality | Color fundus photographs |

| Number of labels | 8 |

| Original data split | Training: 3,500 patients; Off-site: 500 patients; On-site: 1,000 patients |

| Main reference | Li et al., "A benchmark of ocular disease intelligent recognition: One shot for multi-disease detection", 2021 |



## 2. Dataset Purpose



OIA-ODIR is used for developing and evaluating models that recognize multiple ophthalmic diseases from retinal fundus photographs.



In this project, the dataset is used to develop a patient-level multi-label classification model. The model receives the left-eye and right-eye fundus images together with the patient's age and gender, and predicts eight diagnostic labels.



The dataset is intended for research and model evaluation. Model predictions should not be interpreted as a replacement for professional ophthalmological diagnosis.



## 3. Data Composition



Each patient is associated with:

\- A left-eye fundus image.

\- A right-eye fundus image.

\- Age.

\- Gender.

\- Diagnostic keywords for each eye.

\- An eight-dimensional patient-level multi-label vector.



The eight diagnostic categories are:



| Label | Meaning |

|---|---|

| N | Normal |

| D | Diabetic retinopathy |

| G | Glaucoma |

| C | Cataract |

| A | Age-related macular degeneration (AMD) |

| H | Hypertensive retinopathy |

| M | Pathological myopia |

| O | Other diseases |



The labels are assigned at patient level and shared by the two eyes.



## 4. Data Collection and Provenance



The dataset is the OIA-ODIR dataset described in the benchmark publication by Li et al.



The original dataset contains 5,000 patients and 10,000 fundus images. It provides patient-level clinical information and diagnostic annotations.



The exact acquisition devices, clinical sites, recruitment criteria, and detailed annotation protocol should be checked against the original dataset documentation before making further claims.



## 5. Data Splitting



The original dataset provides three subsets:



| Subset | Number of patients | Use in this project |

|---|---:|---|

| Training | 3,500 | Model development and 3-fold cross-validation |

| Off-site | 500 | External evaluation subset provided by the dataset |

| On-site | 1,000 | External evaluation subset provided by the dataset |

| Total | 5,000 | Complete dataset |



The project reports excluding eight training patients whose images were not usable fundus photographs, leaving 3,492 patients for the three-fold development procedure.



The remaining training patients are divided using iterative multi-label stratification with random seed 42. The two eyes belonging to one patient are kept in the same partition.



The Off-site and On-site subsets are reserved for final evaluation and are not used for model fitting or threshold selection.



## 6. Data Preprocessing



The project applies the following image preprocessing steps:



1\. Remove black borders around the fundus image.

2\. Pad the image to a square shape while preserving its aspect ratio.

3\. Resize the cached image to 512 Ã— 512 pixels.

4\. Resize the training input to 448 Ã— 448 pixels.

5\. Normalize image channels using ImageNet mean and standard deviation.

6\. Horizontally flip right-eye images to align the anatomical orientation of both eyes.



The project also applies limited data augmentation, including small rotations, scaling, translation, brightness changes, and contrast changes.



Vertical flipping, 90-degree rotation, and color replacement are not used.



## 7. Data Quality and Known Limitations



The dataset may contain:

\- Differences in color and illumination caused by different imaging devices.

\- Dust or artifacts on the camera lens.

\- Off-center images or incomplete retinal fields.

\- Blurred images.

\- Images that are not usable fundus photographs.

\- Potential noise in diagnostic keywords and patient-level labels.



The eight diagnostic categories are imbalanced. In particular, the hypertensive retinopathy category (H) represents a small proportion of the training data.



The Other (O) category may combine several different ophthalmic conditions.



## 8. Privacy and Ethical Considerations



The project uses the dataset for academic research and model development.



The dataset includes age and gender as clinical attributes. These variables should be handled only for the stated research purpose.



The project should not attempt to identify individual patients from the images or metadata.



The dataset license, redistribution conditions, and any applicable data-use agreement must be checked against the official dataset source before redistribution or public release.



## 9. Intended Use



Intended uses:

\- Research on multi-label ophthalmic disease classification.

\- Comparison of deep learning architectures.

\- Evaluation of bilateral fundus image modeling.

\- Research on combining image features with limited clinical information.



Out-of-scope uses:

\- Autonomous clinical diagnosis without professional review.

\- Replacing ophthalmologists.

\- Making treatment decisions based solely on model predictions.

\- Assuming performance generalizes to populations or imaging devices not represented in the dataset.



## 10. References



Li, N., Li, T., Hu, C., Wang, K., and Kang, H. (2021). A benchmark of ocular disease intelligent recognition: One shot for multi-disease detection. In \*Benchmarking, Measuring, and Optimizing (Bench 2020)\*, Lecture Notes in Computer Science, vol. 12614, pp. 177â€“193. https://doi.org/10.48550/arXiv.2102.07978



\---



\*\*Documentation note:\*\* This datasheet is based on the dataset description and experimental protocol reported in the project report. Dataset licensing, detailed acquisition information, and annotation procedures require verification against the official dataset documentation.

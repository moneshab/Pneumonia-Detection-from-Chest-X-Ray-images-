# FDA  Submission

**Your Name:** Monesha Basker

**Name of your Device:** PneumoDetect - Pneumonia Detection Assistant for Frontal Chest Radiographs


## Algorithm Description 

### 1. General Information
 
#### **Intended Use Statement:** 

The algorithm is intended to assist radiologists by classifying frontal chest X-ray images as either Pneumonia or No Pneumonia using a thresholded convolutional neural network prediction.

#### **Indications for Use:** 

This algorithm is indicated for use on adult frontal chest radiographs acquired in the anterior-posterior (AP) or posterior-anterior (PA) view. It is intended to function as a computer-aided detection (CAD) tool that provides a binary prediction of pneumonia to assist radiologists during image interpretation. Before inference, DICOM metadata are validated to ensure that the study corresponds to chest radiograph acquired in a AP or PA view-position.Pointing back to the EDA, the device is indicated for the adult population, with a mean patient age of approximately 47 years in the training dataset. The dataset also contained both PA and AP radiographs, with approximately 60% PA and 40% AP images. It is indicated for use in a non-emergency interpretation or screening workflow where a radiologist makes the final determination.

#### **Device Limitations:**

The limitations below describe situations where the algorithm is expected to perform poorly or cannot operate safely:
 - Performance may decrease in the presence of multiple co-existing thoracic diseases such as infiltration, pleural effusion, and pulmonary nodules. These abnormalities can resemble pneumonia on chest radiographs. This was supported by the EDA, where pneumonia most frequently co-occurred with Infiltration (about 42% of pneumonia images), followed by Edema, Effusion, and Atelectasis. The pixel intensity analysis also showed considerable overlap between No Finding, Pneumonia, and Infiltration. These are therefore the cases where the algorithm is most likely to fail.
- The algorithm has only been validated on frontal chest radiographs and should not be used on lateral chest radiographs or on non-chest imaging.
- The algorithm requires correctly formatted DICOM images with valid CHEST body-part metadata and AP or PA positioning. The model cannot operate on studies that fail these checks.
- The algorithm assumes the availability of sufficient computational resources (CPU/GPU) for inference. Performance may be slower on limited hardware, making it unsuitable for emergency triage without appropriate computing infrastructure (see Computational Limitations below).

**Computational Limitations:**

Deployment of this device requires loading a VGG16 model, running CNN inference, and performing DICOM preprocessing on each study. The algorithm therefore requires adequate computational resources for timely inference and may not achieve real-time performance on systems without sufficient CPU/GPU capability. This is a computational limitation rather than an algorithmic limitation. Therefore, the device is not intended for time-critical emergency triage unless adequate computing resources are available.

**Clinical Impact of Performance:**

The choice of performance metrics is driven by how false positives and false negatives affect a patient, not just by which metrics are easy to report.
- Recall (sensitivity) matters because pneumonia screening should minimize missed cases. A false negative means a patient who actually has pneumonia is not flagged, which can delay treatment, so the device is designed to keep the radiologist as the final reader rather than rely on the algorithm to catch every case on its own.
- Precision matters because excessive false positives lead to unnecessary follow-up imaging and investigations, add to radiologist workload, and erode trust in the tool over time.
- The F1-score was used to balance precision and recall when selecting the final decision threshold, because the severe class imbalance (pneumonia is only about 1.28% of images) makes accuracy misleading and makes a single balanced metric the right basis for choosing the operating point.

Because the device is positioned as an assistive CAD tool, the radiologist provides the final determination, which limits the clinical risk of the algorithm's own false negatives while still requiring that precision be high enough to avoid burdening the workflow with false positives.


### 2. Algorithm Design and Function

**Algorithmic Flow Chart:**

| **Model's Algorithmic Flow Chart** | 
| --- | 
| <img width="350" height="1200" alt="✏️ In progress" src="https://github.com/user-attachments/assets/a358b1f1-fc07-481e-b07b-0149eccba3dd" /> |


**DICOM Checking Steps:**

Before any image is sent through the model, the DICOM header is checked using pydicom to confirm the study is appropriate for the device. 
Three checks are performed:
1. `BodyPartExamined` field is present with value CHEST. Anything else (for example RIBCAGE), the image is rejected.
2. `PatientPosition` must be either PA or AP, because the model was only trained on these two frontal views.
3. `ImageType` is checked to confirm the image is a PRIMARY image.
If any of the above checks fail, the images are rejected. Only images that pass all of these checks are passed on for preprocessing and prediction.

**Preprocessing Steps:**

Once an image passes the DICOM checks, the raw pixel array is extracted from the DICOM. The image is resized to 224 × 224 to match the model's input size. Because the model is built on VGG16, which expects a 3-channel input, the single-channel grayscale X-ray is stacked into three identical channels. A batch dimension is then added, and the image is passed through VGG16's `preprocess_input` function so that the pixel values match the scale the pretrained network expects. This same VGG16 preprocessing was used during training, so the inference path and the training path are consistent.

**CNN Architecture:**

The classifier uses transfer learning built on a pretrained VGG16 network. The original VGG16 classification layers were removed (`include_top=False`) and all of the convolutional layers were frozen so that VGG16 acts purely as a feature extractor. A custom classification head was then added. It consists of a Global Average Pooling layer, a Dense layer with 256 ReLU neurons, a Dropout layer (0.5), and a final sigmoid output layer.
Global Average Pooling was chosen instead of flattening in order to reduce the number of trainable parameters and lower the risk of overfitting, which is especially important given how small the balanced training set is.

The sigmoid output produces a probability between 0 and 1. A fixed operating threshold is then applied to generate the final binary classification of Pneumonia or No Pneumonia. The probability itself is not displayed as the clinical output. However, view position (i.e., AP or PA) is not used as a direct feature for prediction. Instead, it is used to create a balanced train and validation split as shown in Section 4's EDA to avoid it being a confounder to pneumonia.

### 3. Algorithm Training

**Parameters:**
* Types of augmentation used during training: Augmentation was applied only to the training images using Keras' `ImageDataGenerator`. Small, realistic transformations were used like rotation up to 10 degrees, width and height shifts of 0.05, zoom of 0.1, and a brightness range of 0.9 to 1.1. These were chosen because they reflect the kind of small variation that genuinely occurs during chest X-ray acquisition. No horizontal or vertical flips were used, since flipping is not anatomically appropriate for chest radiographs. Validation images were not augmented and only received the VGG16 preprocessing, so that performance is measured on unmodified images.
* Batch size: 16
* Optimizer learning rate: Adam optimizer with a learning rate of 1 × 10⁻⁴
* Layers of pre-existing architecture that were frozen: all VGG16 convolutional layers (used as a frozen feature extractor)
* Layers of pre-existing architecture that were fine-tuned: none of the VGG16 layers were fine-tuned
* Layers added to pre-existing architecture: Global Average Pooling → Dense(256, ReLU) → Dropout(0.5) -→ Dense(1, Sigmoid)

The model was trained with binary cross-entropy loss, which is appropriate for binary classification. Training was monitored using validation loss and validation AUC, with `ModelCheckpoint` saving the best weights and `EarlyStopping` (patience 5, restoring best weights) stopping training once validation AUC stopped improving.

Two strategies were compared for the class imbalance: 
1. Class weighting: improved recall for pneumonia but produced unstable training and more false positives
2. Balanced downsampling.: gave more stable training and a better balance between precision and recall

Based on these observations, balanced downsampling was selected for the final model.

**Algorithm training performance:**

| **Training and Validation Accuracy** | **Training and Validation Loss** |
| --- | --- |
| <img width="465" height="346" alt="image" src="https://github.com/user-attachments/assets/1ae05a89-19cd-4741-a7af-c767797ec155" /> | <img width="420" height="350" alt="image" src="https://github.com/user-attachments/assets/4a256f3a-87f5-4a26-af23-2baeeddc5292" /> |

| **Per-epoch validation AUC** | **ROC AUC of complete validation dataset** |
| --- | --- |
| <img width="449" height="350" alt="image" src="https://github.com/user-attachments/assets/60a31ac4-e172-4799-bcb6-33163723ee0e" /> | <img width="449" height="350" alt="image" src="https://github.com/user-attachments/assets/c5e77483-4c3e-431e-b829-21bc37902ea5" /> |

The training loss decreased steadily and plateaued at around 0.65, indicating the model learned what it could from the small balanced training set. The validation loss was unstable across epochs, dipping early and then spiking, which reflects both the small balanced training set (2,308 images) and the use of a subset of validation batches each epoch. The per-epoch validation AUC peaked at approximately 0.85 on those subsampled steps, and that checkpoint was restored by early stopping. When evaluated across the complete validation dataset, the restored model achieved a ROC AUC of 0.654.

**P-R Curve:**

|**Precision-Recall Curve** |
| --- |
| <img width="449" height="350" alt="image" src="https://github.com/user-attachments/assets/e1a3c691-71c2-48ed-acc3-95cfcc19df66" /> |

The precision-recall curve shows precision staying near zero across almost the entire recall range, which reflects the model's difficulty in separating the rare pneumonia cases from the majority class.


**Final Threshold and Explanation:**

Rather than using the default classification threshold of 0.5, the threshold was selected by sweeping all thresholds on the validation set and choosing the value that maximized the F1-score, since F1 balances precision and recall and is more meaningful than accuracy on such an imbalanced problem. The F1-versus-threshold curve below was used for this selection.

| **F1-Score vs Threshold** |
| --- |
| <img width="449" height="353" alt="image" src="https://github.com/user-attachments/assets/363761c9-c9e4-4d85-94e6-f526fda8309a" /> |

The optimal threshold was 0.807. At this threshold the model achieved an F1 of approximately 0.05, with precision around 0.035 and recall around 0.09 on the imbalanced validation set. The corresponding validation set confusion matrix had 25 true positives, 681 false positives, 252 false negatives, and 21,430 true negatives. The values are modest, which is consistent with the difficulty of detecting a finding that appears in only about 1.2% of validation images and is heavily overlapping with other features. These results reinforce that the device is best used as a radiologist-assist tool rather than a standalone diagnostic system. Additional model development and validation using a stronger FDA validation dataset with stronger ground truth would be required before clinical deployment.


### 4. Databases

The algorithm was developed using the NIH ChestX-ray14 dataset. It contains 112,120 frontal chest X-ray images from 30,805 patients, labeled for 14 thoracic findings plus a "No Finding" label. Exploratory data analysis was performed on the full dataset before any modelling decisions were made. The key findings that shaped the training and validation sets are summarised below, and the complete analysis is available in the EDA notebook.

| **Disease Frequency Distribution** |
| --- |
| <img width="480" height="300" alt="image" src="https://github.com/user-attachments/assets/b9ff18b4-bf39-4ffa-9f7d-042ea1e7c87e" /> |

A severe class imbalance was observed in the dataset. Pneumonia represented only 1.28% of all images (1,431 of 112,120), while "No Finding" accounted for 53.84%. This imbalance drove two decisions. First, accuracy was rejected as an evaluation metric, because a model can score high simply by predicting "No Pneumonia" for every image. Precision, recall, and F1 were used instead. Second, the training set was balanced by downsampling the majority class so the model had enough pneumonia examples to learn from.

| **Age Distribution** | **Gender Distribution** | 
| --- | --- |
| <img width="449" height="260" alt="image" src="https://github.com/user-attachments/assets/3fabcf85-ed3a-425f-8989-e99a08c47588" /> | <img width="449" height="260" alt="image" src="https://github.com/user-attachments/assets/db2b773e-bceb-47ff-8e30-70ddacee48d3" /> | 

| **View Position Distribution of the entire dataset** | **View Position Distribution in Pneumonia vs No Pneumonia images** |
| --- | --- |
| <img width="449" height="260" alt="image" src="https://github.com/user-attachments/assets/2e47ca29-eed6-435b-86c5-4fc1b7a86a9e" /> | <img width="475" height="301" alt="image" src="https://github.com/user-attachments/assets/9aee4e59-f82f-43fd-95e5-891e581b6a9a" /> |

The demographic analysis supported the intended use and confirmed the data was reasonably balanced. The dataset is made up almost entirely of adults, with a mean age of about 47 years, so the device is indicated for adults rather than pediatric patients. Males made up 56.49% of images and females 43.51%, so both sexes are well represented. PA views accounted for 60.03% of images and AP views for 39.97%, so both view positions are well represented as well. The split was also stratified on both pneumonia status and view position so that the two sets keep similar distributions. Stratifying on view was important because view position is a potential confounder. A larger share of pneumonia cases were acquired in the AP view (about 56%) than non-pneumonia cases (about 40%), likely because sicker patients are imaged with portable AP equipment. To prevent the model from treating AP view as a shortcut for pneumonia, view position was used to stratify the split but was not given to the model as an input.

| **Comorbidities Associated with Pneumonia** | **Disease Co-Occurrence Matrix in Pneumonia Cases** |
| --- | --- |
| <img width="528" height="288" alt="image" src="https://github.com/user-attachments/assets/b01cd96a-23d5-4474-aac4-829e437cf3f5" /> | <img width="495" height="338" alt="image" src="https://github.com/user-attachments/assets/c310e1e0-bccc-4086-8616-c46688fd7545" /> |

Pneumonia rarely appears in isolation. Across the 1,431 pneumonia images there were 1,903 additional disease labels (about 1.33 other findings (maximum of 8)). Pneumonia most commonly co-occurred with Infiltration (605 images, 42.28%), followed by Edema (23.76%), Effusion (18.80%), and Atelectasis (18.31%). The co-occurrence matrix further shows that these comorbidities cluster together. This matters because these findings look very similar to pneumonia on a radiograph, so the model may learn features of the co-occurring disease rather than pneumonia itself, raising the risk of both false positives and false negatives on images with overlapping findings. This is the basis for the comorbidity-related device limitation described in Section 1.

| **Follow-up number vs Disease Count** | **Number of Diseases per Patient** |
| --- | --- |
| <img width="460" height="346" alt="image" src="https://github.com/user-attachments/assets/7ba7f451-d765-4be7-be7c-ebb28f76d1dc" /> | <img width="482" height="302" alt="image" src="https://github.com/user-attachments/assets/3b89de97-dfee-4b30-8843-dafae6e19165" /> |

The data was split at the patient level rather than the image level to prevent data leakage. EDA showed that many patients contributed multiple radiographs (average = 3.64 images/patient), and disease count was strongly positively correlated with follow-up number (r = 0.709), meaning patients with more findings tended to have more imaging studies. The distribution of disease count was also highly right-skewed, indicating complex multi-disease cases are relatively rare in the dataset. If images from the same patient appeared in both the training and validation sets, the model could learn patient-specific characteristics rather than pneumonia-related features, which would produce overly optimistic results. 


| **Pixel Intensity Distribution Across Sampled Images** |
| --- |
| <img width="568" height="344" alt="image" src="https://github.com/user-attachments/assets/b2c21d32-a434-4250-91ea-f4bc11359d02" /> |

A pixel-level analysis compared intensity distributions across No Finding, Pneumonia, and Infiltration images. The distributions overlapped heavily, and no intensity range uniquely identified any one diagnosis. This showed that pneumonia cannot be separated by pixel intensity alone. The model instead needs to learn spatial features such as the pattern and location of lung opacities, which supports the use of a convolutional neural network.


**Description of Training Dataset:** 

An 80/20 patient-level split was created from the full dataset. It was stratified on both pneumonia status and view position so the two sets kept comparable distributions. Because pneumonia is only about 1.28% of images, training on the natural distribution caused the model to predict "No Pneumonia" almost every time. To fix this, the majority class in the training group was randomly downsampled to match the number of pneumonia cases. This produced a balanced training set of 2,308 images (1,154 pneumonia and 1,154 non-pneumonia, a 50/50 split). The set contains adult patients of both sexes across both PA and AP views, with about 60% PA and 40% AP.

**Description of Validation Dataset:** 

The validation set was left at its natural prevalence rather than balanced, so performance would reflect the real world. It contains 22,388 images, of which about 1.24% (277 images) are pneumonia-positive. The view distribution was preserved through stratification (about 60% PA / 40% AP), matching the training distribution. Because the validation set is imbalanced, accuracy looks high at about 96% while precision, recall, and F1 are low. That is why those imbalance-aware metrics were used to judge the model rather than accuracy.

### 5. Ground Truth
It is important to distinguish two different ground truths used at two different stages.

**Training dataset ground truth.** The labels in the NIH ChestX-ray14 dataset were generated using natural language processing (NLP) to mine disease labels automatically from the text of the original radiology reports. The main advantage of this approach is that it made it possible to label over 100,000 chest X-rays across 14 findings without requiring radiologists to manually review every image, making a dataset of this size practical for training deep learning models.
The main limitation is label quality. Although the NLP-generated labels are known to contain errors, introducing noise into both training and evaluation. Pneumonia is especially affected because it is genuinely hard to call on a chest X-ray and radiologists themselves disagree on it. Additional limitations are that only frontal views are included, no clinical history or lab results accompany the labels, and a label of "No Finding" only means no disease was extracted from the report rather than guaranteeing a clinically healthy patient.

**FDA validation dataset ground truth.** The NLP-generated labels are not sufficient for formal FDA validation, so a stronger ground truth would be required. Ideally, each validation image would be independently reviewed by multiple board-certified radiologists, with the final label determined using a (optionally experience-weighted) majority vote. This silver-standard approach reduces the NLP error and also accounts for the known disagreement between radiologists on pneumonia. Where available, it could be reinforced with clinical, laboratory, or follow-up information to provide an even more reliable reference standard. This multi-radiologist approach is consistent with how the CheXNet study established its radiologist benchmark, where four radiologists independently labeled the test set.


### 6. FDA Validation Plan

**Patient Population Description for FDA Validation Dataset:**

For FDA validation, a clinical partner should be identified to collect a dataset that matches the intended use of the device. The dataset should consist of adult frontal chest radiographs acquired in either the PA or AP view, since these are the image types used during model development and evaluation. Pediatric patients and non-frontal chest radiographs should be excluded because they fall outside the intended use of the device.

The validation dataset should include both sexes in proportions that reflect the real clinical population. It should also preserve a realistic AP/PA distribution, since the EDA showed that view position can act as a confounding factor. Unlike the training dataset, the FDA validation dataset should not be artificially balanced. Instead, it should maintain the disease prevalence expected in clinical practice so that the measured precision, recall, and F1-score reflect real-world performance.

Finally, the dataset should contain common thoracic diseases that are frequently pneumonia comorbidities. These findings were identified during EDA as common comorbidities and represent cases where the algorithm is expected to be most challenging.

**Ground Truth Acquisition Methodology:**

Because the device is intended to assist radiologists rather than replace them, a radiologist's interpretation is an appropriate reference standard for validation. To produce a stronger and more reliable ground truth, a silver-standard approach can be used by having at least three board-certified radiologists independently review every validation image. The final label would be determined using a (optionally experience-weighted) majority vote.

Where available, the radiologists' interpretations could also be supported using clinical history, laboratory findings, microbiology results, or follow-up imaging. Combining these sources would provide a more reliable reference standard than the NLP-generated labels used during training.

**Algorithm Performance Standard:**

The primary performance metric should be the F1-score, since it balances precision and recall and is well suited to highly imbalanced datasets such as ChestX-ray14. The F1-score is also the primary metric reported in the CheXNet literature, making it an appropriate benchmark for comparison.

The required performance threshold should be supported by published literature rather than selected arbitrarily. The CheXNet study reported an average radiologist F1-score of 0.387 for pneumonia detection, with individual radiologists ranging from approximately 0.356 to 0.442. CheXNet achieved an F1-score of 0.435. Based on these published results, the device should achieve at least the average radiologist F1-score of 0.387 on the independent FDA validation dataset before being considered suitable for clinical deployment as a radiologist-assist tool.

The current model achieved a validation F1-score of approximately 0.05, which is substantially below this target. These results indicate that additional model development, improved training data, and successful evaluation on an independent FDA validation dataset would be required before the device could be considered for FDA clearance.

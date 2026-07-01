# FDA  Submission

**Your Name:** Monesha Basker

**Name of your Device:** PneumoDetectAssist - Pneumonia Detection Assistant for Frontal Chest Radiographs


## Algorithm Description 

### 1. General Information
 
**Intended Use Statement:** 

The algorithm is intended to assist radiologists by classifying  frontal chest X-ray images as either Pneumonia or No Pneumonia using a thresholded convolutional neural network prediction.

**Indications for Use:** 

This algorithm is indicated for use on adult frontal chest radiographs acquired in the asterior-posterior (AP) or posterior-anterior (PA) view. It is intended to function as a computer-aided detection (CAD) tool that provides a binary prediction of pneumonia to assist radiologists during image interpretation. Before inference, DICOM metadata are validated to ensure that the study corresponds to chest radiograph acquired in a AP or PA view-position. Pointing back to the EDA, the device is indicated for the adult population (mean patient age of approximately 47 years in the NIH dataset) and for both view positions, since the dataset contained roughly 60% PA and 40% AP images. It is indicated for use in a non-emergency interpretation or screening workflow where a radiologist makes the final determination. 

**Device Limitations:**

The limitations below describe situations where the algorithm is expected to perform poorly or cannot operate safely:
 - Performance may decrease in the presence of multiple co-existing thoracic diseases (for example infiltration, pleural effusion, and nodules), since these abnormalities can resemble pneumonia in a chest radiograph. This is supported directly by the EDA: pneumonia most commonly co-occurred with Infiltration (about 42% of pneumonia images), followed by Edema, Effusion, and Atelectasis, and the pixel-intensity analysis showed heavy overlap between No Finding, Pneumonia, and Infiltration. These are exactly the cases where the algorithm is most likely to fail.
- The algorithm has only been validated on frontal chest radiographs and should not be used on lateral chest radiographs or on non-chest imaging.
- The algorithm requires correctly formatted DICOM images with valid CHEST body-part metadata and AP or PA positioning. The model cannot operate on studies that fail these checks.
- The algorithm assumes the availability of sufficient computational resources (CPU/GPU) for inference. Performance may be slower on limited hardware, making it unsuitable for emergency triage without appropriate computing infrastructure (see Computational Limitations below).

**Computational Limitations:**

Deployment of this device requires loading a VGG16 model, running CNN inference, and performing DICOM preprocessing on each study. The algorithm therefore requires adequate computational resources for timely inference and may not achieve real-time performance on systems without sufficient CPU/GPU capability. This is a computational limitation rather than an algorithmic one, and it means the device is not suitable for time-critical emergency triage unless it is run on hardware with appropriate computing power.

**Clinical Impact of Performance:**

The choice of performance metrics is driven by how false positives and false negatives affect a patient, not just by which metrics are easy to report.
- Recall (sensitivity) matters because pneumonia screening should minimize missed cases. A false negative means a patient who actually has pneumonia is not flagged, which can delay treatment, so the device is designed to keep the radiologist as the final reader rather than rely on the algorithm to catch every case on its own.
- Precision matters because excessive false positives lead to unnecessary follow-up imaging and investigations, add to radiologist workload, and erode trust in the tool over time.
- The F1-score was used to balance precision and recall when selecting the final decision threshold, because the severe class imbalance (pneumonia is only about 1.28% of images) makes accuracy misleading and makes a single balanced metric the right basis for choosing the operating point.

Because the device is positioned as an assistive CAD tool, the radiologist provides the final determination, which limits the clinical risk of the algorithm's own false negatives while still requiring that precision be high enough to avoid burdening the workflow with false positives.


### 2. Algorithm Design and Function

<< Insert Algorithm Flowchart >>

**DICOM Checking Steps:**

**Preprocessing Steps:**

**CNN Architecture:**

### 3. Algorithm Training

**Parameters:**
* Types of augmentation used during training
* Batch size
* Optimizer learning rate
* Layers of pre-existing architecture that were frozen
* Layers of pre-existing architecture that were fine-tuned
* Layers added to pre-existing architecture

<< Insert algorithm training performance visualization >> 

<< Insert P-R curve >>

**Final Threshold and Explanation:**

### 4. Databases
 (For the below, include visualizations as they are useful and relevant)

**Description of Training Dataset:** 


**Description of Validation Dataset:** 


### 5. Ground Truth



### 6. FDA Validation Plan

**Patient Population Description for FDA Validation Dataset:**

**Ground Truth Acquisition Methodology:**

**Algorithm Performance Standard:**

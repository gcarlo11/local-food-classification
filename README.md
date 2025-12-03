# Indonesian Local Food Classification 🍛

This repository contains the training and inference pipelines for a highly accurate **Indonesian Local Food Classification** model, leveraging advanced convolutional and Vision Transformer architectures with ensemble learning for optimal performance.

***

## 📊 Dataset

The project utilizes the following public dataset from Kaggle:
* **Indonesian Food Dataset**: [Action DM Dataset](https://www.kaggle.com/datasets/mrasyidridho/action-dm-dataset/data)

***

## 💻 Notebooks

The training process for various models was executed in parallel across several notebooks on the Kaggle platform to maximize efficiency and explore diverse model configurations.

| Notebook | Primary Model Trained | Description |
| :--- | :--- | :--- |
| `Notebook_1.ipynb` | **`convnextv2-large.fcmae_ft_in22k_in1k`** | Training of the ConvNeXt V2 model. |
| `Notebook_2.ipynb` | **`swinv2_large_window12to24_192to384_22kft1k`** | Training of the Swin Transformer V2 Large model, utilizing Mixup and EMA (Exponential Moving Average) strategies. |
| `Notebook_3.ipynb` | **`eva02_large_patch14_448.mim_m38m_ft_in1k`** | Training and inference using the EVA02 Large model with TenCrop TTA (Test-Time Augmentation). |
| `Notebook_4.ipynb` | **`convnext_large.fb_in22k_ft_in1k_384_safar`** | Training and prediction using a specific ConvNeXt Large model variant. |
| `Notebook_5.ipynb` | **Ensemble (Rank 6)** | Final ensemble prediction combining **`convnextv2`**, **`convnext_large`**, **`swinv2`**, and **`eva02`** models with weighted logits. |
| `Notebook_6.ipynb` | **Ensemble (Rank 4)** | Ensemble prediction combining **`convnextv2-large-fcmae`** and **`swinv2`** models with weighted logits. |

***

## 🧠 Trained Models

Due to the large size of the model files (1-2 GB per model), the best-performing checkpoints are provided via public links on Kaggle.

| Model Backbone | Description | Link to Model on Kaggle |
| :--- | :--- | :--- |
| **ConvNeXt Large** | Trained ConvNeXt Large variant. | [Kaggle Model: msafarudinpratama/convnext-large fb-in22k-ft-in1k-384-safar](https://www.kaggle.com/models/msafarudinpratama/convnext-large fb-in22k-ft-in1k-384-safar) |
| **EVA02 Large** | Trained EVA02 Large variant. | [Kaggle Model: gioncarlo11/eva02](https://www.kaggle.com/models/gioncarlo11/eva02) |
| **Ensemble Components** | Includes saved weights for models like `swinv2` and `convnextv2` used in the final ensemble. | [Kaggle Dataset: muanaikhalifah/saved-best-models/data](https://www.kaggle.com/datasets/muanaikhalifah/saved-best-models/data) |

***

## ✨ Ensemble Strategy Highlights

The project achieved its final results by employing a **Weighted Logits Ensemble** across multiple high-performing models. This method combines the output logits of individually trained models, weighting their predictions based on their measured validation accuracy. 
**Example Ensemble Weights:**
The final prediction used a combination of three models weighted by their validation accuracies:

| Model Backbone | Validation Accuracy (Weight) |
| :--- | :--- |
| `swinv2_large_window12to24_192to384_22kft1k` | 0.9190 |
| `eva02_large_patch14_448.mim_m38m_ft_in1k` | 0.9266 |
| `convnextv2_large.fcmae_ft_in22k_in1k` | 0.9239 |


This ensemble approach, combined with advanced **Test-Time Augmentation (TTA)**, significantly boosts the model's robustness and generalization ability.

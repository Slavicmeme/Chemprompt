# ChemPrompt: A Genetic Algorithm-based Prompt Engineering Framework for Enhanced QSAR Prediction with Large Language Models

ChemPrompt is a framework that integrates Large Language Models (LLMs) with RDKit molecular descriptors to enhance molecular representation learning for QSAR analysis and descriptor selection studies.

---

## Environment Setup

To set up the environment for ChemPrompt, clone the repository and create the conda environment:

```bash
git clone {url}
cd Chemprompt
conda env create -f environment.yml
```

Then, set the LLM cache path to specify where models will be stored:

```bash
echo 'export TRANSFORMERS_CACHE={directory_path}' >> ~/.bashrc
source ~/.bashrc
```

---

## 5.1 Incorporating Descriptors Enhances Prompt Representation

This section compares full descriptor-informed prompts against prompts without any descriptor information.  
The experiments are conducted using **Full_descriptors_split_models.ipynb** and **No_description_split_models.ipynb**.  

The variable **DATASETS** specifies the list of datasets to iterate through, and **MODEL_LIST** defines the model repositories and names in the following format:  
`{"repo": "model_repo", "name": "model_name"}`.  
The performance difference between descriptor-informed and descriptor-free prompts is then evaluated across datasets and models.

---

## 5.2 Impact of Descriptor Selection on Model Performance

This section tests whether there exists a subset of descriptors that yields strong performance.  
Random subsets of 10, 30, 50, 70, and 90 descriptors are sampled 100 times each.  

The configuration variable **RANDOM_PLAN** defines how many random samples to evaluate for each descriptor count:

```python
RANDOM_PLAN = {
    10: 100,
    30: 100,
    50: 100,
    70: 100,
    90: 100
}
```
Each mapping condition is iterated, and performance is evaluated to investigate whether smaller subsets of descriptors can match or surpass the full descriptor set.

---

## 5.3 Optimization of Descriptor Subsets via Genetic Algorithm

This section selects an optimized descriptor subset through statistical ranking followed by a Genetic Algorithm (GA).  
After descriptor filtering, **f_regression** ranks the descriptors, and the top **K = 50** candidates initialize the GA process.

Run **Optimization_of_Chemprompt.ipynb** to perform the optimization. Each run writes its generation logs to:

```text
evolutionary_process/<dataset>_<split>_fold_<N>_<model>_GA_<method>/
```

Run **generation_plots/Generation_Plots_From_GA_Logs.ipynb** to:

- discover the generated GA logs;
- visualize performance across generations; and
- update **ga_selected_descriptor_flags.csv** with the final K-bit flag from each completed run.

Subsequent experiments reconstruct the same K-candidate descriptor set and apply the corresponding flag from this CSV.

---

## 5.4 Selection of the Downstream Prediction Model

This section evaluates the GA-selected ChemPrompt representation with **Ridge**, **XGBoost**, and **Random Forest**.

- **downstream_prediction_models.ipynb** compares the three downstream prediction models.
- **ga_selected_descriptor_ml.ipynb** evaluates numerical vectors composed only of GA-selected descriptor values.

Both notebooks read **../ga_selected_descriptor_flags.csv** directly. They do not require a result directory from Section 5.3.

---

## 5.5 ChemPrompt Outperforms Traditional QSAR Baselines

This section compares ChemPrompt with fingerprint, recurrent neural network, and pretrained molecular Transformer baselines.

- **Fingerprint.ipynb** generates fingerprint-based predictions.
- **RNN.ipynb** evaluates RNN and LSTM models.
- **Transformer.ipynb** evaluates pretrained molecular Transformer representations.
- **statistical_baseline.ipynb** performs the statistical comparison.

The statistical notebook selects the newest prediction file for each dataset, split, and baseline method. Enter the fold-level ChemPrompt metrics manually in **CHEMPROMPT_FOLD_RESULTS**. It then performs paired, two-sided Wilcoxon signed-rank tests and applies Bonferroni correction within each `(dataset, split_method, metric, downstream_model)` comparison family.

---

## 5.6 Interpretation of the Performance Improvements Achieved by ChemPrompt

This section analyzes how descriptor information and GA selection affect the learned representation.

- **5.6.1 Changes in the Embedding Space.ipynb** compares no-description, full-descriptor, and GA-selected-descriptor representations. Generated embeddings are cached within the Section 5.6 directory.
- **5.6.2 Consistency and Contribution of GA-Selected Descriptors.py** reconstructs selected descriptor names from **../ga_selected_descriptor_flags.csv** and produces fold-level lists, overlap tables, and Venn diagrams.

---

## 5.7 Ablation Studies

This section contains additional experiments evaluating individual components of ChemPrompt.

- **5.7.1 Ablation Analysis of ChemPrompt Components** examines descriptor information, molecular structure information, and prompt-based LLM representations.
- **5.7.2 Comparison with Alternative Feature-Selection Methods** compares GA selection with alternative feature-selection approaches.

The experiments use the repository-level **ga_selected_descriptor_flags.csv**.

---

## 5.8 Limitations of Direct LLM Inference in QSAR

This section examines the accuracy of LLM inference in QSAR-style question answering.  
Each notebook (**{MODEL_NAME}.ipynb**) loads a specific Hugging Face model and performs Q&A-style prediction following the model’s recommended prompt template.  
Prompt instruction formats differ across datasets.  

---

## 5.9 Robustness of ChemPrompt Against Quantization

This section evaluates the robustness of ChemPrompt under numerical quantization using the optimized descriptor subsets from Section 5.3.

- **Generate_Embeddings_for_Quantization_Comparison.ipynb** generates and saves fold-level embeddings.
- **Evaluate_Performance_from_Saved_Embeddings.ipynb** loads the saved embeddings and trains the downstream Ridge model without reading the GA flag CSV.

Set **EMBEDDING_ROOT** in the evaluation notebook to the prepared embedding directory. The expected layout is:

```text
embeddings/<dataset>/<split_method>/fold<N>/embedding.csv
```

---

Before running **GPT-OSS.ipynb**, please update the Transformers library to the required version:
```bash
pip install --upgrade transformers==4.56.2
```
This ensures compatibility with the GPT-OSS model architecture.

---

## Precomputed Embeddings for GA-Selected Descriptor Subsets

For reproducibility and convenience, we provide precomputed embeddings generated using the final descriptor subsets selected by the GA for each dataset and fold.

The embeddings can be downloaded from Google Drive:

**[Google Drive](https://drive.google.com/file/d/14tKxQDeDtMsbPtH4QBVWvPfJoMrKKrNi/view)**

---

## System Requirements and Contact

All experiments were conducted on **Ubuntu 22.04 LTS**.  
It is recommended to use at least **20 GB VRAM** for float16 precision and **40 GB VRAM** for float32 precision when working with 8B-scale models.  

For questions regarding embedding extraction from GPT-OSS models, please contact:  
**Email:** bbq9088@gmail.com
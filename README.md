# Uncovering Fraud Pathways via Aligned Semantic Interaction: Unifying Accurate Detection with Instance-level Interpretability
This repository contains the implementation of the paper:

# Installing Dependencies
Python 3.9
## Create environment
> conda create -n stchnn python=3.9   
> conda activate fair

## Install pytorch
> conda install pytorch==1.8.0 torchvision==0.9.0 torchaudio==0.8.0 cudatoolkit=11.1 -c pytorch -c conda-forge


## Install other dependencies
> pip install -r requirements.txt
  

# Run the codes
python main.py  

# Benhmark Datasets
* USFSD. The United States Financial Statement Dataset (USFSD) is a benchmark tabular dataset collected from SEC’s Accounting and Auditing Enforcement Releases. It contains 108,399
financial statements with 28 features from 1991 to 2008, of which only 0.7% are fraudulent and the remainder are benign. 
* China-FSD. It is collected from the China Securities Regulatory Commission. It contains 33,664 financial statements with 247 features collected from 2014 to 2022, comprising 4.6% fraud samples.


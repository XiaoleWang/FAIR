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

# China-FSD Construction
## Data Source and Collection 
We construct the China-FSD dataset using publicly disclosed financial statements within the Chinese securities market. Under Chinese statutory regulations, listed companies are mandated to publicly release annual financial statements, which undergo rigorous examination by regulatory authorities. Crucially, regulatory authorities impose sanctions on companies implicated in fraudulent financial statements and subsequently issue public administrative penalty announcements. We also incorporated administrative penalty announcements issued by these authorities to establish ground-truth labels for fraud detection.
We aggregated the raw data from the China Securities Regulatory Commission (CSRC: http://www.csrc.gov.cn/), Shanghai Stock Exchange (SSE: https://www.sse.com.cn/), Shenzhen Stock Exchange (SZSE: https://www.szse.cn/), and Beijing Stock Exchange (BSE: https://www.bse.cn/). We also incorporated administrative penalty announcements issued by these authorities to establish ground-truth labels for fraud detection. We explicitly note that all raw data utilized in this study are open-access.

## Sample Construction
We treat each financial statement as an individual sample. Accordingly, we construct a 247-dimensional feature vector for every sample. These features are categorized into two types: financial and non-financial attributes. Financial attributes are extracted from the balance sheet, income statement, and cash flow statement to directly quantify financial health conditions, such as operating profits. Non-financial attributes capture the governance structure and background, including the industry, number of independent directors, board size.

## Sample Annotation
Ground-truth labels are derived from administrative penalty announcements issued by the CSRC. We establish a precise mapping between penalty records and specific financial statements by parsing the fiscal years explicitly cited in the violation details. Following existing research and expert domain knowledge, we assign binary ground-truth labels to the financial statements. Specifically, a financial statement is labeled as fraud (y=1) if it is implicated in any of the seven critical violation categories:  inflated profits, inflated assets, false statements, delay in disclosure, omission of significant information, fraudulent disclosure, IPO fraud. These categories are selected because these seven violations are highly detrimental. Other violations and non-violations are considered normal, labeled as benign (y=0). 

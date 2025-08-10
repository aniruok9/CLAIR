# ZS-UCDIR
### _Unsupervised Feature Representation Learning for Zero-shot Cross-domain Image Retrieval_

## Requirements
```
  python 3.8.10
  pip install torch==2.0.0
  pip install torchvision==0.15.1
  pip install numpy==1.24.1
  pip install tqdm==4.66.1
  pip install scikit-learn==1.3.1
  pip install pandas==2.0.3 openpyxl==3.1.2
  pip install git+https://github.com/openai/CLIP.git
```

## Set-up
### Download
* [DomainNet Dataset](http://ai.bu.edu/M3SDA/)
### Re-split
Run:
```
data_split/prep_dataset.py
```
### Prep
Run all cells in:
```
domain_mapping.ipynb
save_prompt_embeds.ipynb
```
## Train
Run
```
scripts/sample.sh
```
# This handbook is intended to introduce minimal basic knowledge about eye movements and eye movements analysis. 

## Basic eye movement data analysis
- pixel convertion
- event detection
- data quality
- blink detection 

## Different levels 
sample levels, window levels, and subject levels

## Evaluation 
F1, sensitivity, specificity, balanced-F1 
Physiological properties. 

## End-to-End training strategy 

- When separating training and test dataset, separate on subjects so that we make sure one subject's different trails won't end up in both training and test. 

- When training the model, randomly sample windows from the training datasets. Since we combine different task and different datasets, randomly sample can increase the diversity of what data the mode is currently learning. Paper "Eye Know You Too: Toward Viable End-to-End Eye Movement Biometrics for User Authentication" section D Training has the description of this training strategy. 
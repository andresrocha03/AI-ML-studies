# Classification Notes


### Boosting
Ensemble method that combines several weak learners into a strong learner. The idea is usually to train predictors sequencially, each one trying to correct its predecessor mistake.

    - Refs: HandsON Chap.7 page 155.

#### XGBoost
    - [GeeksForGeeks](https://www.geeksforgeeks.org/machine-learning/xgboost/)
    - [Deep learning is not all you need](https://arxiv.org/abs/2106.03253) paper showing evidence of XGBoost outperforming Deep Neural Networks on tabular data.
    - Optimized gradient boosting because uses techniques such as: regularization, optional histogram-based splitting ( group values into ranges and split based on these ranges instead going through all the values), robust to missing values, etc.


#### LightGBM
    - Splits the tree *leaf-wise* and was designed with histogram-based splitting from the start.
    - [GeeksForGeeks](https://www.geeksforgeeks.org/machine-learning/lightgbm-light-gradient-boosting-machine/)
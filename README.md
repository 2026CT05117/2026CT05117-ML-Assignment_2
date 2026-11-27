# Bank Marketing Classification Using Machine Learning

**BITS Pilani – Work Integrated Learning Programmes Division**

**Programme:** M.Tech Artificial Intelligence and Machine Learning  
**Course:** Machine Learning  
**Assignment:** Comparative Evaluation of Machine Learning Classification Models  
**Student Name:** LOKESHWAR N C  
**Registration Number:** 2026CT05117

---

## A. Problem Statement

The objective of this assignment is to implement and evaluate five machine learning classification algorithms using the Bank Marketing dataset obtained from the UCI Machine Learning Repository.

The classification problem involves predicting whether a bank customer will subscribe to a term deposit based on demographic information, financial characteristics, previous marketing interactions and current campaign-related attributes.

This is a binary classification problem where the target variable represents whether a customer subscribes to a term deposit.

The main objectives of this experiment are:

- Perform exploratory data analysis to understand the dataset characteristics.
- Identify and handle missing values, unknown categories and duplicate records.
- Apply appropriate categorical encoding and numerical feature scaling.
- Implement five machine learning classification algorithms using the same dataset.
- Evaluate each model using six classification performance metrics.
- Compare the models through tabular and graphical representations.
- Identify the most suitable classification model considering the imbalanced nature of the dataset.

---

## B. Dataset Description

### B.1 Dataset Source

The dataset selected for this assignment is the Bank Marketing dataset from the UCI Machine Learning Repository.

The dataset contains information related to direct marketing campaigns conducted by a Portuguese banking institution. These campaigns were based on telephone interactions with customers to promote term deposit subscriptions.

| Parameter | Description |
|---|---|
| Dataset Name | Bank Marketing |
| Dataset Source | UCI Machine Learning Repository |
| Dataset File | bank-full.csv |
| Problem Type | Binary Classification |
| Total Instances | 45,211 |
| Original Input Features | 16 |
| Selected Input Features | 15 |
| Target Variable | y |
| File Format | CSV |
| Delimiter | Semicolon |

**Dataset URL:** https://archive.ics.uci.edu/dataset/222/bank+marketing

### B.2 Dataset Selection Justification

The Bank Marketing dataset was selected because it represents a practical business classification problem involving customer behaviour prediction.

The dataset satisfies the assignment requirements of having at least 1,000 instances and 12 input features. It contains 45,211 instances and 16 original input features, providing sufficient data for training and evaluating multiple classification algorithms.

The dataset includes both numerical and categorical attributes, making it suitable for demonstrating different preprocessing techniques such as categorical encoding, missing-value handling and numerical feature scaling.

Another important characteristic is its imbalanced target distribution. This provides an opportunity to evaluate the limitations of accuracy and understand the importance of additional metrics such as precision, recall, F1 score, ROC-AUC and Matthews Correlation Coefficient.

### B.3 Feature Description

The original dataset contains seven numerical features and nine categorical features.

#### Numerical Features

| Feature | Description |
|---|---|
| age | Age of the customer |
| balance | Average yearly account balance in euros |
| day | Day of the month of the last contact |
| duration | Duration of the last contact in seconds |
| campaign | Number of contacts performed during the current campaign |
| pdays | Number of days since the customer was contacted during a previous campaign |
| previous | Number of contacts performed before the current campaign |

#### Categorical Features

| Feature | Description |
|---|---|
| job | Type of occupation |
| marital | Marital status |
| education | Education level |
| default | Whether the customer has credit in default |
| housing | Whether the customer has a housing loan |
| loan | Whether the customer has a personal loan |
| contact | Communication contact type |
| month | Month of the last contact |
| poutcome | Outcome of the previous marketing campaign |

#### Target Variable

| Original Value | Encoded Value | Description |
|---|---:|---|
| no | 0 | Customer did not subscribe to a term deposit |
| yes | 1 | Customer subscribed to a term deposit |

### B.4 Feature Selection and Data Leakage Prevention

The duration feature represents the length of the last telephone contact with a customer.

This information becomes available only after the telephone conversation has taken place. Including this feature could result in an unrealistically optimistic evaluation when the intended prediction must be made before the current call is completed.

Therefore, the duration feature was excluded from the model input.

The remaining campaign-related attributes are assumed to be available at the intended prediction time.

After removing duration, the dataset contains 15 selected input features consisting of six numerical and nine categorical features.

| Feature Category | Original Count | Selected Count |
|---|---:|---:|
| Numerical Features | 7 | 6 |
| Categorical Features | 9 | 9 |
| Total Input Features | 16 | 15 |

### B.5 Exploratory Data Analysis

Exploratory data analysis was performed to understand the dataset dimensions, feature types, numerical distributions, categorical values, missing values, duplicate records and target class distribution.

The dataset contains 45,211 records and 17 columns, including the target variable.

The numerical attributes exhibit different value ranges, indicating that feature scaling is important for algorithms that are sensitive to feature magnitudes.

The categorical attributes contain multiple categories and require encoding before they can be used by the selected machine learning algorithms.

### B.6 Missing Values and Unknown Categories

The dataset was examined for missing values using the Pandas isna() function.

No explicit null values were identified. However, several categorical features contain the value unknown.

| Feature | Unknown Count | Percentage |
|---|---:|---:|
| job | 288 | 0.64% |
| education | 1,857 | 4.11% |
| contact | 13,020 | 28.80% |
| poutcome | 36,959 | 81.75% |
| Total Unknown Entries | 52,124 | — |

The total unknown count represents feature-level entries rather than unique customer records.

Instead of removing records containing unknown values, these values were retained as explicit categorical levels. This approach avoids unnecessary information loss, particularly because the contact and poutcome features contain a substantial number of unknown entries.

The numerical feature pdays contains the value -1 for 36,954 records. This value indicates that the customer was not previously contacted and is therefore a meaningful dataset-specific value rather than an ordinary missing value.

Consequently, pdays values of -1 were retained.

Median imputation was included in the numerical preprocessing pipeline to handle potential missing numerical values. Constant imputation using unknown was included in the categorical preprocessing pipeline.

### B.7 Duplicate Record Analysis

Duplicate records were identified using the Pandas duplicated() function.

| Parameter | Count |
|---|---:|
| Original Records | 45,211 |
| Duplicate Records | 0 |
| Records After Duplicate Removal | 45,211 |

No duplicate records were found. Therefore, all 45,211 records were retained for further processing.

### B.8 Target Class Distribution

The target variable was examined to understand the distribution of positive and negative classes.

| Target Class | Number of Records | Percentage |
|---|---:|---:|
| No (0) | 39,922 | 88.30% |
| Yes (1) | 5,289 | 11.70% |
| Total | 45,211 | 100.00% |

The dataset has a class imbalance ratio of approximately 7.55:1.

A classifier that predicts every customer as belonging to the negative class would achieve approximately 88.30% accuracy without identifying any actual subscribers.

Therefore, accuracy alone is not sufficient to evaluate model performance on this dataset.

![Class Distribution](results/class_distribution.png)

*Figure 1: Target class distribution of the Bank Marketing dataset.*

### B.9 Data Preprocessing

The following preprocessing operations were implemented before model training.

#### Numerical Feature Processing

The numerical features were processed using:

- SimpleImputer with the median strategy.
- StandardScaler for algorithms requiring feature scaling.

StandardScaler transforms numerical features using the following relationship:

z = (x − μ) / σ

Where:

- x represents the original feature value.
- μ represents the training feature mean.
- σ represents the training feature standard deviation.
- z represents the standardized feature value.

Numerical scaling was applied to Logistic Regression, K-Nearest Neighbors and Gaussian Naive Bayes as part of the selected preprocessing configurations.

Decision Tree and Random Forest were trained without numerical feature scaling because tree-based algorithms are generally insensitive to feature magnitude.

#### Categorical Feature Processing

Categorical features were processed using:

- SimpleImputer with the constant strategy.
- OneHotEncoder for categorical feature transformation.
- handle_unknown="ignore" to support previously unseen categories during inference.

One-hot encoding converts categorical values into binary indicator features without introducing an artificial ordinal relationship between categories.

#### Preprocessing Pipeline

Scikit-learn ColumnTransformer and Pipeline were used to combine numerical and categorical preprocessing operations with the respective classification models.

The preprocessing pipeline was fitted only on the training dataset. The fitted transformations were subsequently applied to the test dataset.

This approach prevents information from the test dataset from influencing the preprocessing parameters.

After preprocessing, the 15 selected input features were transformed into 50 numerical features.

| Feature Category | Feature Count |
|---|---:|
| Numerical Features | 6 |
| Original Categorical Features | 9 |
| One-Hot Encoded Features | 44 |
| Total Transformed Features | 50 |

The transformed training and testing datasets were validated to ensure that they contained no missing or non-finite values.

### B.10 Train-Test Split

The dataset was divided into training and testing subsets using an 80:20 split.

A fixed random seed of 42 was used to ensure reproducibility.

Stratified sampling was applied using the target variable to preserve the original class distribution in both subsets.

| Dataset | Records | Percentage |
|---|---:|---:|
| Training Dataset | 36,168 | 80% |
| Testing Dataset | 9,043 | 20% |
| Total | 45,211 | 100% |

#### Class Distribution After Splitting

| Class | Original Count | Training Count | Testing Count |
|---|---:|---:|---:|
| No (0) | 39,922 | 31,937 | 7,985 |
| Yes (1) | 5,289 | 4,231 | 1,058 |
| Total | 45,211 | 36,168 | 9,043 |

Both the training and testing datasets retained approximately 88.30% negative samples and 11.70% positive samples.

The training and testing indices were verified to ensure that there was no overlap between the two subsets.

#### Dataset Dimensions After Preprocessing

| Dataset | Before Preprocessing | After Preprocessing |
|---|---|---|
| Training Features | 36,168 × 15 | 36,168 × 50 |
| Testing Features | 9,043 × 15 | 9,043 × 50 |

The test dataset was exported as test_data.csv containing 9,043 records and 16 columns, including the encoded target variable.

---

## C. GitHub Repository Link

The complete source code, implementation notebook, trained model pipelines, test dataset, dependencies, evaluation results and graphical visualizations are maintained in the GitHub repository.

**GitHub Repository:** https://github.com/2026CT05117/2026CT05117-ML-Assignment_2

---

## D. Machine Learning Models Used

Five supervised machine learning classification algorithms were implemented and evaluated using the same training and testing datasets.

### D.1 Logistic Regression

Logistic Regression is a supervised classification algorithm that estimates the probability of an instance belonging to a particular class.

It uses the sigmoid function to convert a linear combination of input features into a probability value between zero and one.

The model was selected as a baseline classifier because of its simplicity, interpretability and suitability for binary classification.

**Model Configuration:**

| Parameter | Value |
|---|---|
| Regularization | L2 |
| C | 1.0 |
| Solver | lbfgs |
| Maximum Iterations | 2000 |
| Random State | 42 |
| Numerical Scaling | Enabled |

### D.2 Decision Tree Classifier

A Decision Tree is a supervised learning algorithm that recursively partitions the dataset based on feature values.

The model uses Gini impurity to identify suitable feature splits. Maximum tree depth and minimum leaf size were restricted to reduce the risk of overfitting.

**Model Configuration:**

| Parameter | Value |
|---|---|
| Criterion | Gini |
| Maximum Depth | 10 |
| Minimum Samples per Leaf | 5 |
| Random State | 42 |
| Numerical Scaling | Disabled |

### D.3 K-Nearest Neighbors Classifier

K-Nearest Neighbors is an instance-based classification algorithm that predicts the class of an observation based on the classes of its nearest training samples.

The model uses Euclidean distance to calculate similarity between observations.

Numerical feature scaling was applied because KNN is sensitive to differences in feature magnitude.

**Model Configuration:**

| Parameter | Value |
|---|---|
| Number of Neighbors | 5 |
| Weights | Uniform |
| Distance Metric | Minkowski |
| Distance Parameter (p) | 2 (Euclidean Distance) |
| Search Algorithm | Brute Force |
| Parallel Jobs | -1 |
| Numerical Scaling | Enabled |

### D.4 Gaussian Naive Bayes Classifier

Gaussian Naive Bayes is a probabilistic classification algorithm based on Bayes' theorem.

The algorithm assumes that features are conditionally independent given the class and models feature values using Gaussian distributions.

Although the dataset includes one-hot encoded categorical features that do not strictly follow Gaussian distributions, Gaussian Naive Bayes was implemented as one of the required classification algorithms.

**Model Configuration:**

| Parameter | Value |
|---|---|
| Model Type | Gaussian Naive Bayes |
| Variance Smoothing | 1e-9 |
| Numerical Scaling | Enabled |

### D.5 Random Forest Classifier

Random Forest is an ensemble learning algorithm that combines multiple decision trees to produce a final classification prediction.

Individual trees are trained using bootstrap samples and randomized feature selection. Their predicted class probabilities are aggregated to obtain the final prediction.

This approach generally reduces the variance associated with individual decision trees.

**Model Configuration:**

| Parameter | Value |
|---|---|
| Number of Estimators | 100 |
| Maximum Depth | 15 |
| Minimum Samples per Leaf | 2 |
| Maximum Features | sqrt |
| Bootstrap Sampling | Enabled |
| Random State | 42 |
| Parallel Jobs | -1 |
| Numerical Scaling | Disabled |

The selected configurations were used as reproducible baseline settings. Extensive hyperparameter tuning and class resampling were not performed.

---

### D.6 Evaluation Metrics

The following six evaluation metrics were calculated for each classification model.

| Metric | Description |
|---|---|
| Accuracy | Proportion of correctly classified observations |
| AUC Score | Area under the ROC curve, measuring the model's ability to distinguish positive and negative classes |
| Precision | Proportion of predicted positive observations that are actually positive |
| Recall | Proportion of actual positive observations correctly identified |
| F1 Score | Harmonic mean of precision and recall |
| MCC | Matthews Correlation Coefficient, measuring classification quality using all four confusion matrix outcomes |

The positive class represents customers who subscribed to a term deposit.

Accuracy, precision, recall, F1 score and MCC were calculated using predicted class labels. ROC-AUC was calculated using predicted probabilities for the positive class.

All five models were evaluated using the same unseen test dataset containing 9,043 records.

### D.7 Model Performance Comparison

The following table presents the actual evaluation results obtained during the machine learning experiments.

| ML Model Name | Accuracy | AUC | Precision | Recall | F1 | MCC |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.8933 | 0.7717 | 0.6632 | 0.1786 | 0.2815 | 0.3065 |
| Decision Tree | 0.8900 | 0.7262 | 0.5782 | 0.2202 | 0.3190 | 0.3099 |
| kNN | 0.8874 | 0.7027 | 0.5529 | 0.1975 | 0.2911 | 0.2833 |
| Naive Bayes | 0.8452 | 0.7514 | 0.3708 | **0.4641** | **0.4123** | **0.3271** |
| Random Forest (Ensemble) | **0.8948** | **0.8037** | **0.6826** | 0.1890 | 0.2961 | 0.3220 |

Bold values represent the highest observed score for each evaluation metric.

### D.8 Best Performing Model for Each Metric

| Evaluation Metric | Best Performing Model | Score |
|---|---|---:|
| Accuracy | Random Forest | 0.8948 |
| AUC | Random Forest | 0.8037 |
| Precision | Random Forest | 0.6826 |
| Recall | Gaussian Naive Bayes | 0.4641 |
| F1 Score | Gaussian Naive Bayes | 0.4123 |
| MCC | Gaussian Naive Bayes | 0.3271 |

### D.9 Confusion Matrix Results

The confusion matrix provides a detailed understanding of correct and incorrect predictions.

| ML Model Name | True Negative | False Positive | False Negative | True Positive |
|---|---:|---:|---:|---:|
| Logistic Regression | 7,889 | 96 | 869 | 189 |
| Decision Tree | 7,815 | 170 | 825 | 233 |
| kNN | 7,816 | 169 | 849 | 209 |
| Naive Bayes | 7,152 | 833 | 567 | 491 |
| Random Forest | 7,892 | 93 | 858 | 200 |

Gaussian Naive Bayes correctly identified 491 out of 1,058 actual positive customers, which is the highest number of true positives among the five implemented models.

Random Forest produced the lowest number of false positives, with 93 negative customers incorrectly classified as positive.

---

### D.10 Graphical Representation of Evaluation Metrics

#### D.10.1 Overall Model Performance Comparison

The grouped bar chart compares all five classification models across the six required evaluation metrics.

![Model Performance Comparison](results/metrics_comparison.png)

*Figure 2: Comparison of accuracy, AUC, precision, recall, F1 score and MCC.*

The comparison shows that Random Forest performs better in accuracy, AUC and precision, while Gaussian Naive Bayes performs better in recall, F1 score and MCC.

#### D.10.2 Performance Heatmap

The performance heatmap provides a consolidated representation of all six evaluation metrics for the five classification models.

![Performance Heatmap](results/metrics_heatmap.png)

*Figure 3: Performance heatmap of classification models.*

The heatmap highlights the differences in model performance and demonstrates that high accuracy does not necessarily correspond to high recall or F1 score.

#### D.10.3 Individual Evaluation Metrics

The following visualization compares the performance of each classification model separately for every evaluation metric.

![Individual Evaluation Metrics](results/individual_metrics.png)

*Figure 4: Individual comparison of the six evaluation metrics.*

The highest-performing model for each metric is highlighted in green.

#### D.10.4 ROC Curve Comparison

The Receiver Operating Characteristic curve represents the relationship between the true positive rate and false positive rate across different classification thresholds.

![ROC Curve Comparison](results/roc_curves.png)

*Figure 5: ROC curves of the five classification models.*

Random Forest achieved the highest ROC-AUC score of 0.8037, indicating the strongest overall discrimination ability among the evaluated models.

#### D.10.5 Confusion Matrix Visualization

The confusion matrix visualization illustrates the classification outcomes of each machine learning model.

![Confusion Matrices](results/confusion_matrices.png)

*Figure 6: Confusion matrices of the five classification models.*

The visualization demonstrates that most models correctly identify the majority of negative customers but struggle to identify positive customers.

Gaussian Naive Bayes identifies more positive customers at the cost of a higher number of false-positive predictions.

---

### D.11 Observations on Model Performance

| ML Model Name | Observation About Model Performance |
|---|---|
| Logistic Regression | Logistic Regression achieved an accuracy of 89.33% and precision of 66.32%. However, its recall of 17.86% was the lowest among the evaluated models. The model correctly classified most negative customers but failed to identify a substantial proportion of positive customers. Its AUC of 0.7717 indicates reasonable discrimination ability. |
| Decision Tree | Decision Tree achieved an accuracy of 89.00% and MCC of 0.3099. Compared with Logistic Regression, it improved recall from 17.86% to 22.02% and F1 score from 0.2815 to 0.3190. However, its AUC of 0.7262 was lower than that of Logistic Regression and Random Forest. |
| kNN | KNN achieved an accuracy of 88.74%, which was only slightly higher than the majority-class baseline. It recorded the lowest AUC of 0.7027 and MCC of 0.2833. The high-dimensional feature space created through one-hot encoding may have affected the effectiveness of distance-based classification. |
| Naive Bayes | Gaussian Naive Bayes achieved the highest recall of 46.41%, F1 score of 0.4123 and MCC of 0.3271. Although its accuracy of 84.52% was lower than the majority-class baseline, it correctly identified 491 actual subscribers. Its main limitation was the relatively high number of false-positive predictions. |
| Random Forest (Ensemble) | Random Forest achieved the highest accuracy of 89.48%, AUC of 0.8037 and precision of 68.26%. It produced only 93 false-positive predictions. However, its recall of 18.90% indicates that a large proportion of actual subscribers were not identified at the default classification threshold. |
| Overall Winner for the Dataset | Gaussian Naive Bayes was selected as the overall winner based on the predefined MCC criterion. It achieved the highest MCC, F1 score and recall, demonstrating better positive-class identification and a better observed balance of classification outcomes under the selected experimental settings. |

### D.12 Overall Model Ranking

Considering the imbalanced nature of the dataset, Matthews Correlation Coefficient was selected as the primary metric for overall model comparison.

| Rank | Machine Learning Model | MCC | F1 Score | AUC |
|---:|---|---:|---:|---:|
| 1 | Gaussian Naive Bayes | 0.3271 | 0.4123 | 0.7514 |
| 2 | Random Forest | 0.3220 | 0.2961 | 0.8037 |
| 3 | Decision Tree | 0.3099 | 0.3190 | 0.7262 |
| 4 | Logistic Regression | 0.3065 | 0.2815 | 0.7717 |
| 5 | K-Nearest Neighbors | 0.2833 | 0.2911 | 0.7027 |

### D.13 Overall Winner — Gaussian Naive Bayes

Gaussian Naive Bayes was selected as the overall best-performing model for this experiment based on its MCC score of 0.3271.

The dataset contains a significant class imbalance, with only 11.70% of customers belonging to the positive class.

Although Random Forest achieved the highest accuracy, its recall was considerably lower than that of Gaussian Naive Bayes.

| Evaluation Parameter | Gaussian Naive Bayes | Random Forest |
|---|---:|---:|
| Accuracy | 0.8452 | 0.8948 |
| AUC | 0.7514 | 0.8037 |
| Precision | 0.3708 | 0.6826 |
| Recall | 0.4641 | 0.1890 |
| F1 Score | 0.4123 | 0.2961 |
| MCC | 0.3271 | 0.3220 |
| True Positives | 491 | 200 |
| False Positives | 833 | 93 |
| False Negatives | 567 | 858 |

Gaussian Naive Bayes identified 291 more actual subscribers than Random Forest. This could be beneficial in a marketing campaign where missing potential subscribers represents a significant business opportunity cost.

However, Gaussian Naive Bayes also produced more false-positive predictions, which could increase unnecessary marketing contacts.

Random Forest remains a suitable alternative when higher precision, fewer false positives or stronger probability-ranking performance is more important.

The difference in MCC between Gaussian Naive Bayes and Random Forest is relatively small. Therefore, the conclusion is limited to the selected dataset split, model configurations and classification thresholds. Statistical significance has not been established.

---

## E. Project Structure

    2026CT05117-ML-Assignment_2/
    |
    |-- README.md
    |-- requirements.txt
    |-- test_data.csv
    |-- .gitignore
    |
    |-- model/
    |   |-- 2026CT05117-ML-Assignment_2.ipynb
    |   |-- logistic_regression.joblib
    |   |-- decision_tree.joblib
    |   |-- knn.joblib
    |   |-- naive_bayes.joblib
    |   |-- random_forest.joblib
    |
    |-- results/
        |-- class_distribution.png
        |-- confusion_matrices.png
        |-- individual_metrics.png
        |-- metrics_comparison.png
        |-- metrics_heatmap.png
        |-- model_comparison.csv
        |-- roc_curves.png

### File Description

| File or Directory | Description |
|---|---|
| README.md | Complete project documentation and experimental results |
| requirements.txt | Python library dependencies |
| test_data.csv | Test dataset containing 9,043 records |
| .gitignore | Git exclusion configuration |
| model/ | Complete implementation notebook and serialized model pipelines |
| results/ | Model evaluation results and graphical visualizations |
| model_comparison.csv | Evaluation metrics for all five models |
| *.joblib | Saved preprocessing and classification pipelines |

---

## F. Installation and Execution Instructions

### F.1 Development Environment

The initial implementation and experiments were performed using Google Colab.

| Software or Library | Version |
|---|---|
| Python | 3.13.18 |
| NumPy | 2.4.6 |
| Pandas | 2.2.3 |
| Scikit-learn | 1.6.1 |
| Matplotlib | 3.10.0 |
| Seaborn | 0.13.2 |
| Joblib | 1.6.0 |

### F.2 Clone the Repository

Replace the repository URL with the actual GitHub repository URL.

    git clone https://github.com/2026CT05117/2026CT05117-ML-Assignment_2.git

Navigate to the project directory:

    cd 2026CT05117-ML-Assignment_2

### F.3 Install Dependencies

Install the required Python packages using:

    python -m pip install -r requirements.txt

The requirements.txt file contains the library versions used during the original Colab experiments.

A compatible Python environment is required when reproducing the experiments.

### F.4 Execute the Implementation Notebook

Open the following notebook using Google Colab or a compatible Jupyter Notebook environment:

    model/2026CT05117-ML-Assignment_2.ipynb

For local or Virtual Lab execution, ensure that the working directory is the project root so that relative dataset, model and result paths resolve correctly.

The Colab-specific download cell should be skipped when executing outside Google Colab.

Execute the implementation cells sequentially.

The notebook performs the following operations:

1. Downloads the Bank Marketing dataset from the UCI Machine Learning Repository.
2. Loads and validates the dataset.
3. Performs exploratory data analysis.
4. Identifies missing values, unknown categories and duplicate records.
5. Performs feature selection and target encoding.
6. Creates a stratified 80:20 train-test split.
7. Builds numerical and categorical preprocessing pipelines.
8. Trains the five classification models.
9. Calculates the six required evaluation metrics.
10. Generates confusion matrices and classification reports.
11. Saves the trained model pipelines.
12. Generates model comparison tables and graphical visualizations.
13. Exports the test dataset and verifies the generated project files.

### F.5 Model Persistence

All five trained models were saved using the Joblib library.

Each saved model contains both the fitted preprocessing pipeline and the trained classification algorithm.

This ensures that the same preprocessing transformations are applied when generating predictions from new input data.

The saved model files are available in the model directory.

Serialized model files should be loaded using a compatible Scikit-learn environment.

### F.6 Reproducibility

The following measures were implemented to improve reproducibility:

- Fixed random seed of 42.
- Stratified train-test splitting.
- Consistent training and testing datasets across all five models.
- Preprocessing fitted only on training data.
- Explicit model hyperparameter configurations.
- Recorded Python library versions.
- Saved test dataset.
- Saved trained model pipelines.
- Saved model evaluation results and graphical visualizations.

---

## G. Limitations and Future Improvements

The current experiment provides a baseline comparison of five machine learning classification algorithms.

The following limitations were identified:

- The target variable is significantly imbalanced.
- Most models achieved relatively low recall for the positive class.
- Extensive hyperparameter optimization was not performed.
- Class weighting and oversampling techniques were not applied.
- Model performance was evaluated using a single stratified train-test split.
- Classification thresholds were not optimized.
- Statistical significance of the differences between model performance scores was not evaluated.
- A random stratified split does not establish performance on future marketing campaigns.

Future improvements could include stratified cross-validation, class weighting, training-only resampling, hyperparameter optimization, precision-recall curve analysis and classification threshold optimization.

These improvements should be performed using training and validation data without using the held-out test dataset for model tuning.

---

## H. Conclusion

This assignment successfully implemented and evaluated five supervised machine learning classification algorithms using the UCI Bank Marketing dataset.

The original dataset contained 45,211 records and 16 input features. After excluding the duration feature to reduce the risk of data leakage, 15 input features were retained and transformed into 50 numerical features through preprocessing.

All five classification models were trained and evaluated using a consistent stratified 80:20 train-test split.

Random Forest achieved the highest accuracy of 89.48%, ROC-AUC of 0.8037 and precision of 68.26%.

Gaussian Naive Bayes achieved the highest recall of 46.41%, F1 score of 0.4123 and Matthews Correlation Coefficient of 0.3271.

Considering the imbalanced nature of the dataset, Gaussian Naive Bayes was selected as the overall winner based on the predefined MCC criterion.

The experimental results demonstrate that accuracy alone is insufficient for evaluating classification models on imbalanced datasets. A comprehensive evaluation using multiple performance metrics is necessary to understand the strengths, limitations and practical suitability of different classification algorithms.

---

## I. References

1. UCI Machine Learning Repository – Bank Marketing Dataset.  
   https://archive.ics.uci.edu/dataset/222/bank+marketing

2. Scikit-learn – Machine Learning in Python.  
   https://scikit-learn.org/

3. Scikit-learn – Model Evaluation and Classification Metrics.  
   https://scikit-learn.org/stable/modules/model_evaluation.html

4. Pandas Documentation.  
   https://pandas.pydata.org/docs/

5. NumPy Documentation.  
   https://numpy.org/doc/

6. Matplotlib Documentation.  
   https://matplotlib.org/stable/

7. Seaborn Documentation.  
   https://seaborn.pydata.org/

8. Joblib Documentation.  
   https://joblib.readthedocs.io/

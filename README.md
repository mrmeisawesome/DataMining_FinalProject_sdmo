# Iris Species Classification Project 🌸

This project is the final requirement for the Data Mining course at Universidad de la Costa (CUC). It demonstrates an end-to-end Machine Learning pipeline utilizing the famous Iris Dataset. 

## Workflow Methodology
1. **Data Understanding & Preprocessing:** Loaded the Iris dataset and dropped the unnecessary 'Id' column.
2. **Modeling:** Trained a **Random Forest Classifier** because of its robustness against overfitting and its ability to handle non-linear data efficiently without the need for feature scaling.
3. **Evaluation:** Used an 80/20 train-test split to calculate Accuracy, Precision, Recall, and F1-Score.
4. **Deployment:** Built an interactive web application using Streamlit.

## Features of the Dashboard
- **Interactive Panel:** Users can input custom Sepal and Petal lengths/widths using sliders.
- **Real-Time Prediction:** The model predicts the Iris species instantly.
- **3D Visualization:** Displays a 3D scatter plot highlighting the user's custom input point relative to the original dataset.
- **Additional Visualizations:** Shows a pairplot matrix for deep exploratory data analysis.

## Author
- Sebastian Martinez
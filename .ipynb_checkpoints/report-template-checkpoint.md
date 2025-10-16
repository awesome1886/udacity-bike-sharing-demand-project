# Report: Predict Bike Sharing Demand with AutoGluon

**Name:** [Osamu Kaneko]

### Initial Training

**What did you realize when you tried to submit your predictions? What changes were needed to the output of the predictor to submit your results?**

When I first generated predictions, I realized that some of the predicted values for the bike `count` were negative. Since it's impossible to have a negative number of bike rentals, these values are not valid for the competition. To fix this, I had to add a line of code after generating the predictions to set any negative values to zero. This was done using the following line of code, which filters the DataFrame and sets the `count` to 0 for any row where it was less than 0:
`submission[submission["count"] < 0] = 0`

**What was the top-ranked model that performed?**

To find the top-performing model from the initial training run, I used the `predictor.leaderboard()` command. The best model was **WeightedEnsemble_L2**, which achieved a validation score (`root_mean_squared_error`) of **115.397**. This is an ensemble model that AutoGluon creates by combining the predictions of several other models it trained, typically resulting in better, more robust performance.

### Exploratory Data Analysis and Feature Creation

**What did the exploratory analysis find, and how did you add additional features?**

The exploratory data analysis (EDA) involved creating histograms of all numerical features. From these plots, I observed:
- The target variable, `count`, is heavily skewed to the right, meaning most of the time the rental count is low, with occasional high-demand periods.
- `temp` and `atemp` (temperature and "feels like" temperature) are highly correlated, which is expected.
- `humidity` and `windspeed` have interesting distributions, with a large number of hours having zero windspeed.

Based on the project suggestions and the nature of the data, I decided to add a new feature from the `datetime` column. I extracted the hour of the day into a new column called `hour`. This is a crucial feature because bike rental demand is highly dependent on the time of day (e.g., morning and evening rush hours). I created this feature for both the training and test sets using this code:
`train["hour"] = train["datetime"].dt.hour`
`test["hour"] = test["datetime"].dt.hour`

### How much better did your model perform after adding additional features, and why do you think that is?

The model's performance improved dramatically after adding the new `hour` feature. The initial model had a validation score (RMSE) of **115.397**, while the model with the latest feature achieved a score of **32.018**. A lower RMSE indicates a significant improvement.

This improvement is because the `hour` feature provides critical context to the model. Without it, the model has no way to account for daily cycles like morning commutes, lunch breaks, and evening rush hours, which are strong predictors of bike rental demand. The `hour` feature allows the model to learn these time-based patterns directly, leading to much more accurate predictions.

### Hyperparameter tuning

**How much better did your model perform after trying different hyperparameters?**

The third model, which included hyperparameter optimization (HPO), achieved a validation score of **35.539**. This was slightly *worse* than the score of the model with just the new features (**32.018**).

There are several reasons why the HPO run might not have resulted in a better score:
1.  **Memory Constraints:** To avoid an `OutOfMemoryError`, I had to switch from the `best_quality` preset to the `medium_quality` preset for the HPO run. The lower-quality preset was likely a larger negative factor than any benefit gained from HPO was a positive one.
2.  **Limited Search:** The hyperparameter search was limited to only five trials (`num_trials=5`) and only on one model type (`GBM`). This is a tiny search space and may not have been enough to find a better configuration than AutoGluon's well-tuned defaults.
3.  **AutoGluon's Strong Defaults:** The default settings in AutoGluon's `best_quality` preset are already very strong. A brief, random search for hyperparameters is not guaranteed to outperform them, especially when using a lower-quality preset as well.

### If you were given more time with this dataset, where do you think you would spend more time?

If I had more time, I would focus on three key areas:
1.  **Advanced Feature Engineering:** I would create more sophisticated features from the `datetime` column, such as `day_of_week`, `month`, `year`, and a binary feature for `is_weekend`. This would give the model more context about weekly and seasonal patterns. I would also explore creating interaction features, such as combining the hour of the day with whether it's a working day.
2.  **More Extensive Hyperparameter Tuning:** I would run a much larger HPO search with more `num_trials` (e.g., 50 or 100). I would also expand the search to include other strong models, such as CatBoost (`CAT`) and XGBoost (`XGB`).
3.  **Use a More Powerful Instance:** To overcome the memory errors, I would use a SageMaker instance with more RAM (e.g., an `ml.m5.large`). This would allow me to use the `best_quality` preset for all training runs, including the HPO step, which would likely yield the best results.

### Create a table with the models you ran, the hyperparameters modified, and the Kaggle score.

| model        | preset         | time_limit | tuning_strategy | score   |
|--------------|----------------|------------|-----------------|---------|
| initial      | best_quality   | 600        | Default         | 1.44849 |
| add_features | best_quality   | 600        | Default         | Error   |
| hpo          | medium_quality | 600        | Random Search   | 1.52434 |

### Create a line plot showing the top model score for the three (or more) training runs during the project.

![Training Scores](model_train_score.png)

### Create a line plot showing the top Kaggle score for the three (or more) prediction submissions during the project.

![Kaggle Scores](model_test_score.png)

### Summary

In this project, I successfully trained several models using AutoGluon to predict bike sharing demand. The key takeaway was the immense importance of **feature engineering**; adding a simple `hour` feature dramatically improved the model's performance by allowing it to learn daily demand cycles. This single change reduced the validation RMSE from **115.4** to **32.0**. While the final hyperparameter optimization step did not yield a better score—likely due to memory constraints that forced a lower-quality preset—it demonstrated a powerful technique for further model improvement. The project highlighted the trade-offs between model quality (`best_quality` vs. `medium_quality`), computational resources (memory), and tuning effort. Given more resources, a more extensive feature engineering and HPO process would undoubtedly lead to significant gains in prediction accuracy.
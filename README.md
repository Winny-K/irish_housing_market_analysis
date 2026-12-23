# Irish Housing Market Analysis

A group project for the MSc module Advanced Programming for Business Analytics. We looked at Irish
property sales to help answer a made-up business question: how should a developer split a €500M
budget between safe, steady markets and faster-growing ones?

We used two public datasets, cleaned and merged them, explored the data, grouped the sales with
clustering, and then tried to predict which price tier a sale falls into.

## What the analysis does

1. **Data.** Sales from the Property Price Register (`PPR-ALL.csv`) and the CSO Residential Property
   Price Index (`Price_Index.csv`). We mapped each county to a CSO index region and matched sales to
   the index by region and month. After cleaning, the merged data has 768,011 sales and 13 columns.
2. **Cleaning.** Converted dates, turned price text into numbers, removed duplicates, kept only the
   price index series, and dropped columns we didn't need.
3. **Labels.** Three were created:
   - `High_Value_Property`: price above the 75th percentile for that region and month
   - `Investment_Cluster`: a rule-based segment (high value, emerging = high index growth but not
     high price, or stable)
   - `Investment_Class`: three price tiers within each region and month (bottom 25%, middle 50%,
     top 25%). This is the target for the classifiers.
4. **Exploring.** Price by county, number of sales by county, and a correlation heatmap.
5. **Clustering.** K-Means on a sample of 100,000 sales, trying 2 to 6 clusters and comparing
   silhouette and Davies-Bouldin scores, with 6 clusters in the final model. Hierarchical clustering
   (Ward) on a smaller sample of 10,000. We plotted both with PCA and looked at which counties fall
   into each cluster.
6. **Classification.** Logistic regression and a random forest (500 trees, balanced class weights)
   predicting `Investment_Class` from county, region, the not-full-market-price flag, property
   description and month. 80/20 train/test split. Price itself is not a feature.
7. **Recommendation.** The notebook ends with a suggested split of the €500M across three kinds of
   market.

## Results

- K-Means silhouette score: 0.173 (100,000 sales). Hierarchical: 0.215 (10,000 sales), so the two
  aren't directly comparable.
- Logistic regression: 51.0% accuracy on the test set, but it predicts the middle tier almost every
  time and never predicts the top tier.
- Random forest: 37.8% accuracy, but more even across the three tiers (macro F1 0.38 against 0.28 for
  logistic regression).
- County, transaction type and property type were the most important features for the random forest.

## What's in the repo

- `main.ipynb`: the whole analysis from the raw files to the results
- `Data Preparation.ipynb`: just the cleaning and merging, which writes `Final_Dataset.csv`
- `Exploratory Data Analysis.ipynb`: just the exploration, which reads `Final_Dataset.csv`

The input data, `Final_Dataset.csv` and the saved `.pkl` models are not in the repo (they're large and
listed in `.gitignore`).

## Running it

You need Python 3 and Jupyter, plus pandas, numpy, matplotlib, seaborn and scikit-learn:

```
pip install pandas numpy matplotlib seaborn scikit-learn jupyter
jupyter notebook
```

Download the two input files and put them next to the notebooks:

- Property Price Register: https://www.propertypriceregister.ie/
- CSO price index (HPM06): https://data.gov.ie/en_GB/dataset/hpm06-residential-property-price-index

Then run `main.ipynb` from the top, or run `Data Preparation.ipynb` first if you only want the
exploration notebook.

In `main.ipynb` the model-fitting code is commented out and each model is loaded from a `.pkl` file
instead (`scaler.pkl`, `kmeans_model.pkl`, `agglomerative_model.pkl`, `logistic_regression_model.pkl`,
`random_forest_model.pkl`). Since those files aren't in the repo, use the commented-out fitting code in
place of each `pickle.load` to train the models yourself.

## Things to know

- It's student coursework with a made-up client, so the budget split at the end is an illustration,
  not investment advice.
- The models are weak. The clusters overlap quite a bit, and neither classifier does well on all three
  tiers.
- The price index only has one value per region and month, so every sale in the same region and month
  gets the same index value. Its correlation with individual sale prices was low (0.08).
- Clustering was done on samples of the data, not all 768,011 sales.

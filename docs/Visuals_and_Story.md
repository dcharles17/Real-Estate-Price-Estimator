Figure 1: SalePrice Histogram (Descriptive Visualization)
![Histogram Screenshot](../images/Histogram.png)  


This histogram shows the distribution of home sale prices in the dataset. The distribution is right-skewed, with most homes priced below $200,000 but a smaller number of luxury homes extending past $500,000. This skewness highlights why predictive modeling is important — averages alone do not adequately represent typical home values, and price estimates need to account for outliers.

Figure 2: Living Area vs. SalePrice Scatter Plot (Descriptive Visualization)
![Scatter Plot Screenshot](../images/Scatter.png)  


The scatter plot illustrates the relationship between living area square footage (GrLivArea) and sale price. As expected, larger homes tend to sell for more, but the trend is not perfectly linear — some homes with similar square footage sell for vastly different prices depending on location, age, or quality. This supports the hypothesis that both numeric and categorical features are needed in the predictive model.

Figure 3: Average Price by Neighborhood (Descriptive Visualization)
![Bar Graph Screenshot](../images/Bar.png)  


The bar chart compares the average sale prices across different neighborhoods. It clearly shows significant variation: some neighborhoods have average prices nearly double others. This emphasizes the importance of Neighborhood as a categorical feature, and validates the use of one-hot encoding in the Random Forest model. Including neighborhood data helps ensure predictions reflect location-driven value differences.

Figure 4: Prediction Output with RMSE Context (Predictive Visualization)
![Prediction Screenshot](../images/Prediction.png)  


When a user inputs property details, the app outputs an estimated price along with the model’s Root Mean Squared Error (RMSE). For example, if the predicted price is $212,000 and RMSE is $25,000, the realistic range is approximately $187,000 to $237,000. This prediction plus margin of error empowers users to make informed decisions with an understanding of uncertainty.

Figure 5: Monitoring & Maintenance Logs (Operational Visualization)
![Logs Screenshot](../images/Logs.png)  


Each prediction is logged with timestamp and anonymous ID, enabling monitoring and future retraining. These logs are viewable and downloadable in the dashboard, fulfilling the requirement for maintenance tools and supporting transparency in model usage.
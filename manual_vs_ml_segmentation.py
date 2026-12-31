import pandas as pd
import numpy as np
from dateutil.relativedelta import relativedelta
from functools import reduce
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
import xgboost as xgb

# Globally suppress scientific notation

# Apply global formatting option to 2 decimal places
pd.options.display.float_format = '{:.2f}'.format

# Suppress scientific notation globally for NumPy arrays
np.set_printoptions(suppress=True, precision=2)

# Import dataset
df_opps = pd.read_csv("df_opps.csv")

print(df_opps.head())
print(df_opps.info())

# ---Splitting the Dataframe---

# Remove Regular Giving
df_sg = df_opps[df_opps['type'] != 'Regular'].copy()

print(df_sg.head())
print(df_sg.info())

# Split the dataframe
end_year = df_sg['close_date'].dt.year.max()

first_5_years = df_sg[df_sg['close_date'].dt.year <= end_year - 5].copy()
last_5_years = df_sg[df_sg['close_date'].dt.year > end_year - 5].copy()

print("Number of rows for first_5_years: ", first_5_years.shape[0])
print("Number of rows for last_5_years: ", last_5_years.shape[0])

# ---Manual RFM Segmentation---

# Define the end date
end_date = max(first_5_years['close_date'])

# Create a function to generate RFMT features
def generate_rfmt(data):

    """Generate features indicating the recency, frequency, monetary value, and tenure (RFMT) of donor activities"""

    # Identify the last gift date, first gift date, frequency, and monetary value for each donor
    df = data.groupby(['contact_id']).agg({
        'close_date': ["max", "min"],
        'amount': ["count", "sum"]
        })
    
    df.columns = ['last_gift_date', 'first_gift_date', 'frequency', 'monetary_value'] # This works if we know the column order and want to set new names directly

    df['last_gift_date'] = pd.to_datetime(df['last_gift_date']).dt.date
    df['first_gift_date'] = pd.to_datetime(df['first_gift_date']).dt.date

    # Calculate the time elapsed since the last gift in months
    df['recency'] = df['last_gift_date'].apply(lambda d: (relativedelta(end_date, d).years * 12) + relativedelta(end_date, d).months) 
    # Calculate the time between last and first gifts in months
    df['tenure'] = df.apply(lambda row: (relativedelta(row['last_gift_date'], row['first_gift_date']).years * 12) + relativedelta(row['last_gift_date'], row['first_gift_date']).months, axis = 1)

    # df = df.drop(['last_gift_date', 'first_gift_date'], axis = 1)

    df = df.reset_index()

    return df

df_rfmt = generate_rfmt(first_5_years)

plt.figure(figsize=[10, 6])
sns.boxplot(df_rfmt['recency'])
plt.show()

plt.figure(figsize=[10, 6])
sns.boxplot(df_rfmt['frequency'])
plt.show()

np.percentile(df_rfmt['frequency'], [5, 10, 15, 20, 25, 50, 75, 80, 85, 90, 95])

plt.figure(figsize=[10, 6])
sns.boxplot(df_rfmt['monetary_value'])
plt.show()

np.percentile(df_rfmt['monetary_value'], [5, 10, 15, 20, 25, 50, 75, 80, 85, 90, 95])

# Define mutually exclusive boundaries
cond_champions = (
    (df_rfmt['recency'] <= 12)
    & (df_rfmt['frequency'] >= 7) # 90th percentile
    & (df_rfmt['monetary_value'] >= 500) # 90th percentile rounded down
)

cond_loyalists = (
    (df_rfmt['recency'] <= 12)
    & (df_rfmt['frequency'] >= 2)
    & (~cond_champions)  # Excludes Champions
)

cond_recent_one_timers = (
    (df_rfmt['recency'] <= 12)
    & (df_rfmt['frequency'] == 1)
)

cond_at_risk_repeat = (
    (df_rfmt['recency'] > 12)
    & (df_rfmt['recency'] <= 24)
    & (df_rfmt['frequency'] > 1)
)

cond_at_risk_single = (
    (df_rfmt['recency'] > 12)
    & (df_rfmt['recency'] <= 24)
    & (df_rfmt['frequency'] == 1)
)

cond_lapsed_2_3yr = (
    (df_rfmt['recency'] > 24)
    & (df_rfmt['recency'] <= 36)
)

cond_deeply_lapsed = (
    df_rfmt['recency'] > 36
)  # Explicitly captures > 36 months

# Apply conditions
conditions = [
    cond_champions,
    cond_loyalists,
    cond_recent_one_timers,
    cond_at_risk_repeat,
    cond_at_risk_single,
    cond_lapsed_2_3yr,
    cond_deeply_lapsed,
]

choices = [
    '1_Champions',
    '2_Loyalists',
    '3_Recent_One_Timers',
    '4_At_Risk_Repeat',
    '5_At_Risk_Single',
    '6_Lapsed_2_3Yr',
    '7_Deeply_Lapsed_3YrPlus',
]

df_rfmt['manual_rfm_segment'] = np.select(conditions, choices, default='Unassigned')

# Verification check: Must return 0
assert(df_rfmt['manual_rfm_segment'] == 'Unassigned').sum() == 0, "Not Exhaustive!"

df_rfmt.groupby('manual_rfm_segment')['contact_id'].count()

# ---Machine Learning Predictive Model---

# Gift amount trend (slope)
def calculate_slope(df_donor):
    # Rule 1: A donor with fewer than 2 gifts in the 5-year window has 0 slope
    if len(df_donor) < 2:
        return 0.0

    # Calculate time array (in months) from first gift in the window
    x = (
        df_donor['close_date'] - df_donor['close_date'].min()
    ).dt.days.values / 30.44
    y = df_donor['amount'].values

    # Rule 2: If all gifts were given on the exact same day, time variance is 0
    x_var = np.var(x, ddof=1)
    if x_var == 0 or np.isnan(x_var):
        return 0.0
    # np.var(x, ddof=1) calculates the sample variance of x.
    # By default, np.cov uses ddof=1 (Delta Degrees of Freedom) for sample covariance.
    # To make the division mathematically correct, we must add ddof=1 to np.var so that both the numerator and the denominator use the same n-1 scaling factor.

    # Rule 3: Compute covariance safely
    cov_matrix = np.cov(x, y)
    cov_xy = cov_matrix[0, 1]
    # np.cov(x, y)[0, 1] extracts the covariance between x and y.
    # NumPy's np.cov function returns a 2 x 2 covariance matrix.
    # [0, 1] (and [1, 0]) is the covariance between x and y.

    # If covariance itself returned NaN, return 0.0
    if np.isnan(cov_xy):
        return 0.0

    return cov_xy / x_var

# Group raw transaction list by contact_id and apply
trend_series = (
    first_5_years.groupby('contact_id')
    .apply(calculate_slope, include_groups=False)
    .reset_index(name='gift_amount_trend')
)

print(trend_series.head())
print(trend_series.info())

# Time Between Gifts (Giving Rhythm)
def calculate_sd(df_donor):
    
    # Donors with fewer than 3 gifts have fewer than 2 intervals (cannot compute std dev)
    if len(df_donor) < 3:
        return 0.0

    # 1. Ensure transactions are in chronological order
    sorted_dates = df_donor['close_date'].sort_values()

    # 2. Compute the gap in days between each consecutive gift
    # .diff() subtracts date[i-1] from date[i]; dropna() drops the first NaT entry
    gaps_in_days = sorted_dates.diff().dt.days.dropna()

    # 3. Calculate standard deviation of the gaps (in days)
    sd = gaps_in_days.std()

    # Handle edge case where all gifts occurred on the same day (std is NaN)
    return 0.0 if pd.isna(sd) else sd

# Group raw transaction log by donor_id and apply
sd_intervals = (
    first_5_years.groupby('contact_id')
    .apply(calculate_sd, include_groups=False)
    .reset_index(name='sd_time_between_gifts')
)

print(sd_intervals.head())
print(sd_intervals.info())
 
# Month of Last Gift (Seasonality)

# Convert to object/string or categorical type
df_rfmt['last_gift_month_cat'] = (
    pd.to_datetime(df_rfmt['last_gift_date'])
    .dt.month_name()  # e.g., 'December'
)

# One-hot encode for modeling
month_dummies = pd.get_dummies(
    df_rfmt[['contact_id', 'last_gift_month_cat']],
    prefix='last_gift_month',
    columns=['last_gift_month_cat'],
    drop_first=True,
    dtype=int
).groupby('contact_id', as_index=False).max()

print(month_dummies.head())
print(month_dummies.info())
 
# Maximum Single Gift (Giving Capacity)
max_gift = first_5_years.groupby('contact_id', as_index=False)['amount'].agg(max_gift = 'max')
 
# ---Merge Features---

# List of dataframes to merge
dfs_to_merge = [df_rfmt, trend_series, sd_intervals, month_dummies, max_gift]

# Merge all at once
features = reduce(lambda left, right: pd.merge(left, right, on='contact_id', how='inner'), dfs_to_merge)

print(features.head())
print(features.info())

# ---Target Variable---

# 1. Get the complete list of unique donors active in Years 1-5
donor_universe = features[['contact_id']].drop_duplicates()

# 2. Sum donations for Years 6-10
y6_y10_sums = (
    last_5_years.groupby('contact_id')['amount']
    .sum()
    .reset_index(name='target_5yr_amount')
)

# 3. Left join back to the donor universe and fill churned donors with $0
target = pd.merge(
    donor_universe, y6_y10_sums, on='contact_id', how='left'
)

target['target_5yr_amount'] = target['target_5yr_amount'].fillna(0.0)

print(target.head())
print(target.info())

# Inspect the distribution of the target variable
plt.figure(figsize=[10, 6])
sns.histplot(target['target_5yr_amount'])
plt.show()

# Set the target value to the 99th percentile cap for the top 1% donors
cap_value = target['target_5yr_amount'].quantile(0.99)

target['target_5yr_amount'] = np.where(target['target_5yr_amount'] > cap_value, cap_value, target['target_5yr_amount'])

plt.figure(figsize=[10, 6])
sns.histplot(target['target_5yr_amount'])
plt.show()

# Check there are no zeros or negatives in first_5_years['Amount']
print(min(first_5_years['amount']))

# ---Training---

# 'contact_id' must be sorted in the same order in X and y 
X = features.sort_values('contact_id')
y = target.sort_values('contact_id')['target_5yr_amount']

# Store IDs separately for evaluation and linking predictions later
donor_ids = X['contact_id'].copy()

# Drop the primary contact ID and any date columns from X
X = X.drop(
    columns=[
        'contact_id',
        'last_gift_date',
        'first_gift_date',
        'last_gift_month_cat'
    ]
)

# Confirm X and y have the same number of rows
len(X) == len(y)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Set up the model
model = xgb.XGBRegressor(
    objective='reg:tweedie',
    tweedie_variance_power=1.5,  # Control point: between 1.0 (Poisson) and 2.0 (Gamma)
    n_estimators=300,
    learning_rate=0.05,
    max_depth=4,  # Keep shallow to prevent overfitting on major donor outliers
    random_state=42,
)

# Fit on our Years 1-5 features (X) and Years 6-10 actual target (y)
model.fit(X_train, y_train)

# Predict 5-year expected donor value
preds = model.predict(X_test)

# ---Evaluation---

eval_df = X_test.copy()

# Pull manual RFM segment and actual 5-year target using the test set index
eval_df['manual_rfm_segment'] = df_rfmt.loc[X_test.index, 'manual_rfm_segment']
eval_df['actual_target_amount'] = y_test

# Add ML predictions
eval_df['ml_predicted_amount'] = preds

# Re-attach donor ID
eval_df['donor_id'] = donor_ids.loc[X_test.index]

eval_df.info()

# ---Cumulative Revenue Curve---

# "If we can only afford to send direct mail or conduct outreach to the top $K\%$ of our donor database, how many actual dollar donations does each method capture?"

# ---Step 1. Calculate Cumulative Revenue Curves---

# 1. Sort by ML predicted amount (highest priority first)
ml_sorted = eval_df.sort_values(
    by='ml_predicted_amount', ascending=False
).reset_index(drop=True)

ml_sorted['ml_cum_revenue'] = ml_sorted['actual_target_amount'].cumsum()

# 2. Sort by Manual RFM segment (Champions first, then Loyalists, etc.)

# Define the strict priority order explicitly
segment_priority = [
    '1_Champions',
    '2_Loyalists',
    '3_Recent_One_Timers',
    '4_At_Risk_Repeat',
    '5_At_Risk_Single',
    '6_Lapsed_2_3Yr',
    '7_Deeply_Lapsed_3YrPlus',
]

# Convert column to Categorical with custom ordering
eval_df['manual_rfm_segment'] = pd.Categorical(
    eval_df['manual_rfm_segment'], categories=segment_priority, ordered=True
)

# Now sorting honors the exact list order, regardless of alphabetical spelling
manual_sorted = eval_df.sort_values(
    by=['manual_rfm_segment', 'recency'], ascending=[True, True]
).reset_index(drop=True)

manual_sorted['manual_cum_revenue'] = manual_sorted[
    'actual_target_amount'
].cumsum()

# 3. Create percentage axis (0% to 100% of donor base targeted)
donor_count = len(eval_df)
percentile_axis = np.linspace(0, 100, donor_count)
total_revenue = eval_df['actual_target_amount'].sum()

# ---Step 2. Plot the Cumulative Revenue Lift Chart
plt.figure(figsize=(10, 6))

# Plot ML Model line
plt.plot(
    percentile_axis,
    (ml_sorted['ml_cum_revenue'] / total_revenue) * 100,
    label='Tweedie XGBoost (ML)',
    color='#1f77b4',
    lw=2.5,
)

# Plot Manual RFM line
plt.plot(
    percentile_axis,
    (manual_sorted['manual_cum_revenue'] / total_revenue) * 100,
    label='Manual RFM Rules',
    color='#ff7f0e',
    lw=2.5,
    linestyle='--',
)

# Plot Baseline (Random Selection)
plt.plot(
    [0, 100],
    [0, 100],
    label='Random Targeting Baseline',
    color='gray',
    linestyle=':',
)

plt.title(
    'Cumulative Revenue Captured: ML vs. Manual RFM',
    fontsize=14,
    pad=15,
)
plt.xlabel('% of Total Donor Database Targeted', fontsize=12)
plt.ylabel('% of Total Actual Revenue Captured ($)', fontsize=12)
plt.xlim(0, 100)
plt.ylim(0, 105)
plt.grid(True, alpha=0.3)
plt.legend(fontsize=11)
plt.tight_layout()
plt.show()

# Calculate exact dollar and percentage lift at the critical 15% budget mark
idx_15 = int(len(eval_df) * 0.15)
ml_15_rev = ml_sorted.loc[idx_15, 'ml_cum_revenue']
manual_15_rev = manual_sorted.loc[idx_15, 'manual_cum_revenue']

lift_dollars = ml_15_rev - manual_15_rev
lift_pct = (lift_dollars / manual_15_rev) * 100

print(f'At 15% mailing capacity:')
print(f'Additional Revenue Captured by ML: ${lift_dollars:,.2f}')
print(f'Relative Lift: +{lift_pct:.1f}%')

# ---SHAP---
import shap

# 1. Initialize TreeExplainer with my trained Tweedie XGBoost model
explainer = shap.TreeExplainer(model)

# 2. Calculate SHAP values for the test set features
shap_values = explainer(X_test)

# 3. Generate the summary beeswarm plot
plt.figure(figsize=(10, 6))
shap.summary_plot(shap_values, X_test, show=False, max_display=10)
plt.title('SHAP Feature Importance: Drivers of 5-Year Donor Value', pad=15)
plt.tight_layout()
plt.show()
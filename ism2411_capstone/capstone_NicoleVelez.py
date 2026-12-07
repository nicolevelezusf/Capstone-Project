"""
ISM2411 Capstone — Small-Business Loan Portfolio Analysis
Author: [Nicole Velez]
Date:   [12/6/26]

Business Questions:
  1. [Do smaller businesses pay a higher interest rate due to the higher rate of risk?]
  2. [Do loan totals peak in any specific time of year?]
  3. [How does the default rate change as credit scores fall?]

AI Disclosure: [Defining words like default and application date]
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# ── 1. LOAD ───────────────────────────────────────────────────
DATA_FILE = "data/capstone_finance.csv"  
df = pd.read_csv(DATA_FILE)
print("Raw shape:", df.shape)
print(df.head())
df.info()
print(df.isnull().sum())

print("\nIndustry counts (raw):")
print(df["Industry"].value_counts(dropna=False))
print("\nLoan Status counts (raw):")
print(df["Loan Status"].value_counts(dropna=False))
print("\nRegion counts (raw):")
print(df["Region"].value_counts(dropna=False))
# ── 2. CLEAN ──────────────────────────────────────────────────
# Document every decision with a comment explaining WHY.

# Standardize column names
# Reason: lowercase names with underscores prevent typos and keep column references consistent
df.columns = df.columns.str.lower().str.replace(" ", "_")

# ── 2. CLEAN ──────────────────────────────────────────────────
# Document every decision with a comment explaining WHY.

# Standardize column names
# Reason: lowercase names with underscores prevent typos and keep names consistant
df.columns = df.columns.str.lower().str.replace(" ", "_")

# Drop rows missing essential identifiers
# Reason: cannot track loan timing or monthly trends without an application date
df = df.dropna(subset=["application_date"])

# Parse application_date — coerce bad dates to NaT, then drop unparseable dates
# Reason: dates have to be datetime objects to analyze seasonal loan peaks, and invalid text cannot be guessed
df["application_date"] = pd.to_datetime(df["application_date"], errors="coerce")
df = df.dropna(subset=["application_date"])

# Fix money columns (loan_amount and profit): strip "$" and ",", convert to float
# Reason: currency symbols store amounts as text strings, which prevents summing or averaging dollar values; negative profit is kept because it reflects default losses
for col in ["loan_amount", "profit"]:
    df[col] = df[col].astype(str).str.replace("$", "", regex=False)
    df[col] = df[col].str.replace(",", "", regex=False).astype(float)

# Remove impossible values that describe() reveals
# Reason: 9999 employees is a placeholder entry error rather than a real small business and would distort business-size comparisons
df = df[df["employees"] != 9999]

# Fill missing credit_score with median (low %, aggregate impact minimal)
# Reason: median preserves 91 valid loan records without letting extreme scores skew the distribution
df["credit_score"] = df["credit_score"].fillna(df["credit_score"].median())

# Fill missing region with "Unknown"
# Reason: preserves 128 valid loan records for non-regional questions instead of dropping them
df["region"] = df["region"].fillna("Unknown")

# Fix industry typos: case and spaces first, then the misspellings
# Reason: inconsistent capitalization, extra spaces, and typos ("Resturants", "Constrction") split valid industries into duplicate groups
df["industry"] = df["industry"].str.strip().str.title()
df["industry"] = df["industry"].replace(
    {"Resturants": "Restaurants", "Constrction": "Construction"}
)

# Remove duplicates
# Reason: exact duplicate loan rows would double-count loans and over count portfolio totals
df = df.drop_duplicates()

print("\nClean shape:", df.shape)
print("\nMissing values (clean):")
print(df.isnull().sum())

# ── 3. DERIVED COLUMNS ────────────────────────────────────────
# Extract month and quarter for seasonal analysis (Question 2)
df["month"] = df["application_date"].dt.month
df["quarter"] = df["application_date"].dt.quarter

# Create a boolean flag for defaulted loans (Question 3)
df["is_default"] = df["loan_status"] == "Default"

# Group employees into business-size tiers (Question 1)
df["business_size"] = pd.cut(
    df["employees"],
    bins=[-1, 10, 50, 1000],
    labels=["Micro (0-10)", "Small (11-50)", "Medium (51+)"],
)

# ── 4. DESCRIPTIVE SUMMARY ───────────────────────────────────
print("\nDescriptive summary (clean):")
print(df.describe())
print("\nTotal loan volume:", df["loan_amount"].sum())
print("Total portfolio profit:", df["profit"].sum())
print("Overall default rate:", f"{df['is_default'].mean():.2%}")

# ── 5. BUSINESS QUESTION 1 ────────────────────────────────────
# [Do smaller businesses pay a higher interest rate due to the higher rate of risk?]
q1_summary = df.groupby("business_size", observed=False).agg(
    loan_count=("loan_id", "count"),
    avg_interest_rate=("interest_rate", "mean"),
    default_rate=("is_default", "mean"),
    )
print("\nQuestion 1 — Interest Rate & Default Rate by Business Size:")
print(q1_summary)

plt.figure(figsize=(8, 5))
sns.barplot(data=df, x="business_size", y="interest_rate", errorbar=None)
plt.title("Average Interest Rate by Business Size")
plt.xlabel("Business Size (Number of Employees)")
plt.ylabel("Average Interest Rate (%)")
plt.tight_layout()
plt.savefig("charts/q1_interest_rate_by_size.png", dpi=150, bbox_inches="tight")
plt.show()
# [Smaller businesses do not pay higher in interest rates regardless of a higher risk, the rates stay average across Micro(10.08%), Small(10.05%), and Medium(10.17%) even though the rate of defaulting rises the smaller the business is.]

# ── 6. BUSINESS QUESTION 2 ────────────────────────────────────
# [Do loan totals peak in any specific time of year?]
q2_summary = df.groupby("month").agg(
    loan_count=("loan_id", "count"),
    total_loan_amount=("loan_amount", "sum"),
)
print("\nQuestion 2 — Monthly Loan Volume:")
print(q2_summary)

plt.figure(figsize=(9, 5))
sns.lineplot(data=q2_summary.reset_index(), x="month", y="total_loan_amount", marker="o")
plt.title("Total Loan Amount by Application Month")
plt.xlabel("Month (1 = Jan, 12 = Dec)")
plt.ylabel("Total Loan Amount ($)")
plt.xticks(range(1, 13))
plt.tight_layout()
plt.savefig("charts/q2_monthly_loan_totals.png", dpi=150, bbox_inches="tight")
plt.show()
#[Findings: Loan totals peak in March reaching $5.9 and in September reaching $5.2]

# ── 7. BUSINESS QUESTION 3 ────────────────────────────────────
# [How does the default rate change as credit scores fall?]
df["credit_tier"] = pd.cut(
    df["credit_score"],
    bins=[0, 599, 649, 699, 749, 900],
    labels=["Poor (<600)", "Fair (600-649)", "Good (650-699)", "Very Good (700-749)", "Excellent (750+)"],
)
q3_summary = df.groupby("credit_tier", observed=False).agg(
    loan_count=("loan_id", "count"),
    default_rate=("is_default", "mean"),
    avg_profit=("profit", "mean"),
)
print("\nQuestion 3 — Default Rate by Credit Score Tier:")
print(q3_summary)

plt.figure(figsize=(9, 5))
sns.barplot(data=df, x="credit_tier", y="is_default", errorbar=None)
plt.title("Default Rate by Credit Score Tier")
plt.xlabel("Credit Score Tier")
plt.ylabel("Default Rate")
plt.tight_layout()
plt.savefig("charts/q3_default_rate_by_credit.png", dpi=150, bbox_inches="tight")
plt.show()
# Finding: [The default rate increases as the credit score falls.]
# ── 8. SAVE CLEAN DATA ────────────────────────────────────────
df.to_csv("data/clean_data.csv", index=False)
print("\nClean data saved to data/clean_data.csv")
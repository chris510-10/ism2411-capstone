

# ISM2411 Capstone — Finance Dataset Analysis
# Author: Christopher Wathington
# Date: December 6, 2026

# Business Questions:
# 1. How does the default rate change as credit scores fall?
# 2. Which industries make the bank money, and which lose it?
# 3. Do riskier borrowers pay enough extra interest to cover the losses?

# AI Disclosure: AI was used to fix the small errors in my code and to make sure my data was properly cleaned.


import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


# ── 1. LOAD ───────────────────────────────────────────────────

DATA_FILE = "data/capstone_finance.csv"

df = pd.read_csv(DATA_FILE)

print("Raw shape:", df.shape)
print(df.head())

print("\nMissing values:")
print(df.isnull().sum())


# ── 2. CLEAN ──────────────────────────────────────────────────

# Standardize column names to make them easier to work with
df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")

# Remove duplicate rows so loans are not counted more than once
df = df.drop_duplicates()

# Convert application dates into date format
# Invalid dates become missing values
df["application_date"] = pd.to_datetime(
    df["application_date"], errors="coerce"
)

# Remove dollar signs and commas from loan amounts and profit
# Convert both columns to numbers for calculations
for column in ["loan_amount", "profit"]:
    df[column] = (
        df[column]
        .astype(str)
        .str.replace("$", "", regex=False)
        .str.replace(",", "", regex=False)
    )
    df[column] = pd.to_numeric(df[column], errors="coerce")

# Convert remaining analysis columns to numbers
for column in ["interest_rate", "term_months", "credit_score", "employees"]:
    df[column] = pd.to_numeric(df[column], errors="coerce")

# Remove rows missing important information needed for the analysis
df = df.dropna(
    subset=["loan_amount", "profit", "interest_rate", "loan_status"]
)

# Remove extra spaces and standardize text capitalization
for column in ["industry", "region", "loan_status"]:
    df[column] = df[column].astype("string").str.strip().str.title()

# Fill missing regions with Unknown instead of removing those loans
df["region"] = df["region"].fillna("Unknown")

print("\nClean shape:", df.shape)

print("\nMissing values after cleaning:")
print(df.isnull().sum())


# ── 3. DERIVED COLUMNS ────────────────────────────────────────

# Group credit scores into ranges to compare default rates
credit_bins = [0, 579, 669, 739, 799, 850]

credit_labels = [
    "Poor (300-579)",
    "Fair (580-669)",
    "Good (670-739)",
    "Very Good (740-799)",
    "Excellent (800-850)"
]

df["credit_group"] = pd.cut(
    df["credit_score"],
    bins=credit_bins,
    labels=credit_labels,
    include_lowest=True
)

df["credit_group"] = (
    df["credit_group"]
    .cat.add_categories(["Unknown"])
    .fillna("Unknown")
)

# Create a column that identifies loans that defaulted
df["defaulted"] = (df["loan_status"] == "Default").astype(int)


# ── 4. DESCRIPTIVE SUMMARY ────────────────────────────────────

print("\nDescriptive statistics:")
print(df[
    ["loan_amount", "interest_rate", "term_months",
     "credit_score", "employees", "profit"]
].describe())

print("\nLoan status counts:")
print(df["loan_status"].value_counts())


# ── 5. BUSINESS QUESTION 1 ────────────────────────────────────
# How does the default rate change as credit scores fall?

credit_analysis = (
    df.dropna(subset=["credit_score"])
    .groupby("credit_group", observed=True)
    .agg(
        loan_count=("loan_id", "count"),
        default_count=("defaulted", "sum"),
        default_rate=("defaulted", "mean")
    )
    .reset_index()
)

credit_analysis["default_rate_percent"] = (
    credit_analysis["default_rate"] * 100
)

print("QUESTION 1: Default Rate by Credit Score")

print(credit_analysis[
    ["credit_group", "loan_count", "default_count",
     "default_rate_percent"]
].to_string(index=False))

# Create chart showing the default rates by their credit score
plt.figure(figsize=(9, 5))

sns.barplot(
    data=credit_analysis,
    x="credit_group",
    y="default_rate_percent"
)

plt.title("Loan Default Rate by Credit Score")
plt.xlabel("Credit Score Group")
plt.ylabel("Default Rate (%)")
plt.xticks(rotation=20, ha="right")
plt.tight_layout()

plt.savefig("charts/question_1_default_rate.png", dpi=300)
plt.close()

# Print the highest and lowest default rates
if not credit_analysis.empty:
    highest_default = credit_analysis.loc[
        credit_analysis["default_rate"].idxmax()
    ]

    lowest_default = credit_analysis.loc[
        credit_analysis["default_rate"].idxmin()
    ]

    print(
        f"Finding: {highest_default['credit_group']} had the highest "
        f"default rate ({highest_default['default_rate_percent']:.1f}%), "
        f"while {lowest_default['credit_group']} had the lowest "
        f"({lowest_default['default_rate_percent']:.1f}%)."
    )


# ── 6. BUSINESS QUESTION 2 ────────────────────────────────────
# Which industries make the bank money, and which lose it?

industry_analysis = (
    df.groupby("industry")
    .agg(
        loan_count=("loan_id", "count"),
        total_profit=("profit", "sum"),
        average_profit=("profit", "mean")
    )
    .sort_values("total_profit", ascending=False)
    .reset_index()
)

print("QUESTION 2: Profit by Industry")

print(industry_analysis.to_string(
    index=False,
    formatters={
        "total_profit": "${:,.2f}".format,
        "average_profit": "${:,.2f}".format
    }
))

# Create chart comparing the total profit by the industry
plt.figure(figsize=(10, 6))

sns.barplot(
    data=industry_analysis,
    x="total_profit",
    y="industry"
)

plt.title("Total Bank Profit by Industry")
plt.xlabel("Total Profit ($)")
plt.ylabel("Industry")
plt.axvline(0, linewidth=1)
plt.tight_layout()

plt.savefig("charts/question_2_industry_profit.png", dpi=300)
plt.close()

# Print the most and least profitable industries
if not industry_analysis.empty:
    best_industry = industry_analysis.iloc[0]
    worst_industry = industry_analysis.iloc[-1]

    print(
        f"Finding: {best_industry['industry']} had the highest total "
        f"profit (${best_industry['total_profit']:,.2f}), while "
        f"{worst_industry['industry']} had the lowest "
        f"(${worst_industry['total_profit']:,.2f})."
    )


# ── 7. BUSINESS QUESTION 3 ────────────────────────────────────
# Do riskier borrowers pay enough extra interest to cover the losses?

risk_analysis = (
    df.dropna(subset=["credit_score"])
    .groupby("credit_group", observed=True)
    .agg(
        loan_count=("loan_id", "count"),
        average_interest_rate=("interest_rate", "mean"),
        average_profit=("profit", "mean"),
        total_profit=("profit", "sum"),
        default_rate=("defaulted", "mean")
    )
    .reset_index()
)

print("QUESTION 3: Interest Rates and Profit by Credit Score")

print(risk_analysis.to_string(
    index=False,
    formatters={
        "average_interest_rate": "{:.2f}%".format,
        "average_profit": "${:,.2f}".format,
        "total_profit": "${:,.2f}".format,
        "default_rate": "{:.1%}".format
    }
))

# Create chart comparing the interest rates and their corresponding average profit
fig, ax1 = plt.subplots(figsize=(9, 5))

sns.barplot(
    data=risk_analysis,
    x="credit_group",
    y="average_interest_rate",
    ax=ax1
)

ax1.set_title("Average Interest Rate and Profit by Credit Score")
ax1.set_xlabel("Credit Score Group")
ax1.set_ylabel("Average Interest Rate (%)")
ax1.tick_params(axis="x", rotation=20)

# Add average profit as a second line on the chart
ax2 = ax1.twinx()

sns.lineplot(
    data=risk_analysis,
    x="credit_group",
    y="average_profit",
    marker="o",
    linewidth=2,
    ax=ax2
)

ax2.set_ylabel("Average Profit per Loan ($)")

plt.tight_layout()

plt.savefig("charts/question_3_interest_and_profit.png", dpi=300)
plt.close()

# Compare the riskiest and safest credit groups
if len(risk_analysis) >= 2:
    riskiest_group = risk_analysis.iloc[0]
    safest_group = risk_analysis.iloc[-1]

    print(
        f"Finding: {riskiest_group['credit_group']} borrowers paid an "
        f"average rate of {riskiest_group['average_interest_rate']:.2f}%, "
        f"compared with {safest_group['average_interest_rate']:.2f}% "
        f"for {safest_group['credit_group']} borrowers."
    )

    print(
        f"Average profit per loan was "
        f"${riskiest_group['average_profit']:,.2f} for the riskiest "
        f"group and ${safest_group['average_profit']:,.2f} "
        f"for the safest group."
    )


# ── 8. SAVE CLEAN DATA ────────────────────────────────────────

# Save the cleaned dataset for future use
df.to_csv("data/clean_data.csv", index=False)

print("Charts saved in the charts folder.")
print("Clean data saved to data/clean_data.csv")
print("Capstone analysis complete.")

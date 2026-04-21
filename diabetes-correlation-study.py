# -*- coding: utf-8 -*-
"""
Created on Wed Nov 29 13:29:58 2023

@author: kenne
"""

# Import necessary libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats

# Load the diabetes dataset
df = pd.read_csv('Dataset-Diabetes.csv')


# Replacing the string values in the 'Class' column
df['CLASS'] = df['CLASS'].replace({'N': 0, 'Y': 1, 'P': 2})


# Display the first few row s of the dataset
print(df.head(110))
print()

# Check for missing values
print(df.isnull().sum())
print()

# or
"""
# Check df for missing values
missing_data = df.isnull()
missing_data.head(5)
# Run for loop to check for missing values
for column in missing_data.columns.values.tolist():
    print(column)
    print (missing_data[column].value_counts())
    print("")
"""

# Explore the data (similar to the engine-size and price example)
# For example, let's explore the correlation between BMI and AGE
plt.scatter(df['BMI'], df['AGE'])
plt.xlabel('BMI')
plt.ylabel('AGE')
plt.title('Scatter Plot of BMI vs AGE')
plt.show()

#print(df.dtypes)

# Using pandas corr() function
numeric_columns = df.select_dtypes(include=[np.number])
print("Correlation Matrix:")
print(numeric_columns.corr())

#print(df.corr())

# Calculate Pearson correlation coefficient and p-value
pearson_coef, p_value = stats.pearsonr(df['Cr'], df['Urea'])
print("The Pearson Correlation Coefficient is", pearson_coef, "with a P-value of P =", p_value)

print("Since our coefficient is >0.7 but <0.9, we conclude that we are observing a high positive correlation between BMI and Age.")
print()


# Age, BMI & Class
#print(df[['AGE', 'CLASS']].head())
#print()

non_diabetic_rows = df[df['CLASS'] == 0]
print(non_diabetic_rows[['AGE', 'BMI', 'CLASS']].head(10))
print()

# Scatter plot for Age and BMI
plt.scatter(non_diabetic_rows['AGE'], non_diabetic_rows['BMI'])
plt.xlabel('BMI')
plt.ylabel('AGE')
plt.title('Scatter Plot of Age vs BMI for Non-Diabetic Class (Class=0)')
plt.show()

diabetic_rows = df[df['CLASS'] == 1]
print(diabetic_rows[['AGE', 'BMI', 'CLASS']].head(10))
print()

plt.scatter(diabetic_rows['AGE'], diabetic_rows['BMI'])
plt.xlabel('BMI')
plt.ylabel('AGE')
plt.title('Scatter Plot of Age vs BMI for Diabetic Class (Class=1)')
plt.show()

prob_diabetic_rows = df[df['CLASS'] == 2]
print(prob_diabetic_rows[['AGE', 'BMI', 'CLASS']].head(10))
print()

plt.scatter(prob_diabetic_rows['AGE'], prob_diabetic_rows['BMI'])
plt.xlabel('BMI')
plt.ylabel('AGE')
plt.title('Scatter Plot of Age vs BMI for Prob-Diabetic Class (Class=2)')
plt.show()

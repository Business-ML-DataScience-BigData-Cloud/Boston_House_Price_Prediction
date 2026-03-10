import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error

import warnings
warnings.filterwarnings("ignore")

# Path
df = pd.read_csv(r"Dataset\Boston Housing Data.csv")
data = df.dropna()
print(data)


# Separating Input/Independent variables (x) & Output/Dependent/Focus/Target/Crieterian Variable

# Independent Variables (x)
# 1.   CRIM:  Crime rate(How much crime happens in the town.)
# 2.   ZN:    Residential land zoning(Proportion of residential land zoned for large yards over 25,000 sq.ft.)
# 3.   INDUS: Industrial proportion(factories and industrial buildings.)
# 4.   CHAS:  Charles River dummy(area next to the Charles River(1) or not(0).)
# 5.   NOX:   Nitric oxides concentration(Air pollution level in area (parts per 10 million))
# 6.   RM:    Avg. number of rooms(per dwelling)
# 7.   AGE:   Old housing proportion(% of owner-occupied units built before 1940)
# 8.   DIS:   Distance to major employment centers(Weighted distances to five Boston employment centers)
# 9.   RAD:   Highway accessibility(Access to radial highways)
# 10.  TAX:   Property tax rate(Full-value property tax rate per $10,000)
# 11.PTRATIO: Pupil-teacher ratio(By town)
# 12. LSTAT:  Lower status population(% of population considered lower socioeconomic status)


# Dependent Variable(y)
# 13. Price:  Target Variable for Prediction 

x = data[['CRIM', 'ZN', 'INDUS', 'CHAS', 'NOX', 'RM', 'AGE', 'DIS', 'RAD', 'TAX', 'PTRATIO', 'LSTAT', ]]
y = data['Price']


# Spliting data into training & testing data
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42) # Shuffling data with randomness of a seed value 42

print(x_train)

print(y_train)

print(x_test)

print(y_test)


# Creating a new LinearRegression model object
model = LinearRegression()

# Training the model with training data
model.fit(x_train, y_train)

# Making model to predict
y_pred = model.predict(x_test)

# Result
print("Predcited Prices:", y_pred.astype(int))
print("\n")
print("Actual Prices:", y_test.values)

# Identifying the error b/w predicted & actual values
mse = mean_squared_error(y_pred, y_test)
print(mse.astype(int))


# Predicting a new house price in Boston
CRIM = 0.02731
ZN = 0
INDUS = 7.07
CHAS = 0
NOX =0.469
RM = 6.421
AGE = 78.9
DIS = 4.9671
RAD = 2
TAX = 242
PTRATIO = 17.8
LSTAT = 9.14


new_input = np.array([[CRIM, ZN, INDUS, CHAS, NOX, RM, AGE, DIS, RAD, TAX, PTRATIO, LSTAT]])
predicted_prices = model.predict(new_input)


print(f'''Predicted Price of a house with; 

1. Crime Rate:                         {CRIM}, 
2. Big house land:                     {ZN}, 
3. Distance from Industrial Area:      {INDUS},
4. House near to Charles river:        {CHAS}, 
5. Air Quality Index or Air Pollution: {NOX}, 
6. Rooms in the house:                 {RM}, 
7. Age of the house since 1940:        {AGE}; 
8. Distance from Employement centers:  {DIS}, 
9. Access to High way:                 {RAD}, 
10. Tax:                               {TAX}, 
11. Pupil-Teacher Ratio:               {PTRATIO}, 
12. Lower Income Status:               {LSTAT}, 

is:  ${predicted_prices.astype(int)}''')


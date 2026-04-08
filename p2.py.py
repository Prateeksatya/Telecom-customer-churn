import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
df=pd.read_csv("telecom_customer_churn.csv",usecols=[0,1,2,5,10,11,15,26,28,30,35,36],nrows=1200)
print(df)

print(df.head())
print("==========================")
print(df.shape)
print(df.describe())
print(df.info())
print(df.isnull().sum())

df['Offer'] = df['Offer'].replace(['None', 'null', ' ', '?'], np.nan)

df['Offer']=df['Offer'].fillna("No offers")

df['Offer'] = df['Offer'].str.strip()

df["Churn Category"]=df["Churn Category"].fillna("stayed")

df['Churn Category'] = df['Churn Category'].str.strip()
print(df.isnull().sum())

print(df.info())
print(df.describe())

sns.countplot(x='Customer Status', data=df)
plt.show()

sns.heatmap(df.corr(numeric_only=True), annot=True)
plt.show()
sns.boxplot(x='Customer Status', y='Total Charges', data=df)
plt.show()

sns.countplot(x='Offer', hue='Customer Status', data=df)
plt.show()

df_encoded = pd.get_dummies(df, drop_first=True)
sns.countplot(x='Churn Category', hue='Customer Status', data=df)
plt.xticks(rotation=45)
plt.title("Churn Category vs Churn")
plt.show()


#Classificstion prediction
X = df_encoded.drop('Customer Status_Stayed', axis=1)
y = df_encoded['Customer Status_Stayed']
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.preprocessing import StandardScaler
# Scaling
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
X_train_scaled = pd.DataFrame(X_train_scaled, columns=X_train.columns)
X_test_scaled = pd.DataFrame(X_test_scaled, columns=X_test.columns)
model_clf = LogisticRegression(max_iter=2000)
model_clf.fit(X_train_scaled, y_train)
y_pred = model_clf.predict(X_test_scaled)

print("Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred))
prediction = model_clf.predict(X_test_scaled)
print(prediction)


#Linear Regression
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_squared_error

X_reg = df_encoded.drop('Total Charges', axis=1)
y_reg = df_encoded['Total Charges']
Xr_train, Xr_test, yr_train, yr_test = train_test_split(X_reg, y_reg, test_size=0.2,random_state=42)
rf=LinearRegression()
rf.fit(Xr_train, yr_train)

yr_pred = rf.predict(Xr_test)
plt.scatter(yr_test, yr_pred)

plt.plot(
    [yr_test.min(), yr_test.max()],
    [yr_test.min(), yr_test.max()]
)

plt.xlabel("Actual Total Charges")
plt.ylabel("Predicted Total Charges")
plt.title("Actual vs Predicted with Ideal Line")
plt.show()
print("Improved R2:", r2_score(yr_test, yr_pred))

print("MSE:", mean_squared_error(yr_test, yr_pred))

prediction = rf.predict(Xr_test)

print("Predicted Total Charges:", prediction)

import numpy as np
import pandas as pd

df1 = pd.read_csv('Department.csv')
# print(df1.head(2))

df2 = pd.read_csv('Employee.csv')
# print(df2.head(2))

# Now merge the both datasets 
df = pd.merge(df1,df2,on='department_id')
print(df.head(10))

print(df.info())

from sklearn.preprocessing import LabelEncoder
lb = LabelEncoder()

df['department_name'] = lb.fit_transform(df[['department_name']])
df['employee_name'] = lb.fit_transform(df[['employee_name']])
df['employee_behaviour'] = lb.fit_transform(df[['employee_behaviour']])

# print(df.head(2))

x = df.drop(columns = ['employee_behaviour'])
y = df['employee_behaviour']

from sklearn.model_selection import train_test_split
x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2,random_state=42)

from sklearn.ensemble import RandomForestClassifier
rf = RandomForestClassifier()

rf.fit(x_train,y_train)

import joblib

joblib.dump(rf,'lr_model.pkl')
print("Model saved as lr_model.pkl")
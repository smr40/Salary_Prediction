
import streamlit as st
import pandas as pd
import numpy as np
import tensorflow as tf
from sklearn.preprocessing import LabelEncoder,StandardScaler,OneHotEncoder
import pickle


## load the file trained_model,onehot,label,pickle
model = tf.keras.models.load_model('salary_model.h5')

with open('label_encoder_gender.pkl','rb') as file:
    label_encoder_gender = pickle.load(file)

with open('one_hot_encoder_geography.pkl','rb') as file:
    one_hot_encoder_geography = pickle.load(file)

with open('salary_scaler.pkl','rb') as file:
    scaler = pickle.load(file)

st.title('Salary Regression Model')

##user input
geography=st.selectbox('Geography',one_hot_encoder_geography.categories_[0])
gender=st.selectbox('Gender',label_encoder_gender.classes_)
age=st.slider('Age',18,100)
balance=st.number_input('Balance')
credit_score=st.number_input('Credit Score')
Num_of_products=st.slider('Num Of Products',1,4)
has_cr_card=st.selectbox('Has Credit Card',[0,1])
is_active_member=st.selectbox('Is active member',[0,1])
tenure=st.slider('Tenure',0,10)
exited = st.selectbox('Exited',[0,1])

##prepare the input data
input_data = pd.DataFrame({
'CreditScore' : [credit_score],
'Gender' : [label_encoder_gender.transform([gender])[0]],
'Age' : [age],
'Tenure' : [tenure],
'Balance' : [balance],
'NumOfProducts' : [Num_of_products],
'HasCrCard' : [has_cr_card],
'IsActiveMember' : [is_active_member],
'Exited' : [exited],
})

#one hot encoded geography
geography_encoded = one_hot_encoder_geography.transform([[geography]]).toarray()
geography_encoded_df = pd.DataFrame(geography_encoded,columns=one_hot_encoder_geography.get_feature_names_out(['Geography']))

##Combine the input data with geography encoded df

input_data = pd.concat([input_data.reset_index(drop=True),geography_encoded_df],axis=1)

##scaled the data

input_data_scaled = scaler.transform(input_data)

##prediction
prediction = model.predict(input_data_scaled)
predicted_salary=float(prediction[0][0])

st.write(f"💰 Predicted Salary is : ${predicted_salary:,.2f}")

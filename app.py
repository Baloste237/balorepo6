import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns 
import pickle 
import streamlit as st 

@st.cache_data
def load_data(dataset):
    df= pd.read_csv(dataset) 
    return df

st.sidebar.image('images/logo_foot.PNG')

def main():
    st.markdown("<h1 style= 'text-align: center; color : brown ;' > Streamlit  Diabet  App <h1>", unsafe_allow_html=True)
    st.markdown("<h2 style= 'text-align: center; color : black ;' >   Diabet  Studies in Cameroon <h2>", unsafe_allow_html=True)

    menu= ['Home', 'Analysis', 'Data Visualisation', 'Machine Learning']
    data= load_data('diabetes.csv')
    choice = st.sidebar.selectbox(" Select Menu", menu)
    if choice == 'Home':
        left, middle,right= st.columns([2,3,2])
        with middle:
            st.image("images/sjm_logo.jpeg", width=300)
            st.write("le diabete est réel au pays")

    elif choice == 'Analysis':
        st.subheader(" Analysis of Diabet Dataset")
        st.write(data.head())
        if st.checkbox("Summary"):
            st.write(data.describe())
        elif st.checkbox("Correlation"):
            fig= plt.figure(figsize=(15,15))
            st.write(sns.heatmap(data.corr(), annot=True, cmap='Blues'))
            st.pyplot(fig)

    elif choice == 'Data Visualisation':
        if st.checkbox("Countplot"):
            fig=plt.figure(figsize=(10,5))
            sns.countplot(x='Age', data=data)
            st.pyplot(fig)
        elif st.checkbox("Scatterplot"):    
            fig2=plt.figure(figsize=(10,5))
            sns.scatterplot(x='Age', y='Glucose', data=data, hue='Outcome')
            st.pyplot(fig2)
    
    elif choice == 'Machine Learning':
        tab1, tab2, tab3 = st.tabs([
    "📋 Data",
    "📊 Visualisation",
    "😷 Prediction"
])

        uploaded_file= st.sidebar.file_uploader( 'uploade csv_file ', type=["csv"])
        
        if uploaded_file: 
            df=load_data(uploaded_file)
            with tab1:
                st.subheader('Loaded dataset')
                st.write(df)

            with tab2: 
                st.subheader("histogram Glucose")
                fig=plt.figure(figsize=(8,8))
                sns.histplot(x='Glucose', data=df)
                st.pyplot(fig)
    
            with tab3: 
                model= pickle.load(open ('model_dump.pkl', 'rb'))
                X = df.drop(columns=["Outcome"], errors="ignore")
                prediction = model.predict(X)

                st.subheader('Prediction')
                pp = pd.DataFrame(prediction, columns=["Prediction"])
                ndf= pd.concat([df,pp], axis=1)
                ndf.Prediction.replace(0,"No_ diabete", inplace=True)
                ndf.Prediction.replace(1,"diabete", inplace=True)
                st.write(ndf)


if __name__ == '__main__' :
    main()

        
import streamlit as st
import numpy as np
import pandas as pd

x = st.slider('x')  # 👈 this is a widget
y = st.button('y')
z = st.checkbox('z')
a = st.selectbox('a', [1, 2, 3])
st.write(x, 'squared is', x * x)
st.write(y)
st.write('z value is ',z)
st.write('a value is ',a)


st.text_input("Your name", key="name")

# You can access the value at any point with:
st.session_state.name


if st.checkbox('Show dataframe'):
    chart_data = pd.DataFrame(
       np.random.randn(20, 10),
       columns=['a', 'b', 'c','d','e','f','g','h','i','j'])

    chart_data




df = pd.DataFrame({
    'first column': [1, 2, 3, 4],
    'second column': [10, 20, 30, 40]
    })

option = st.selectbox(
    'Which number do you like best?',
     df['first column'])

'You selected: ', option



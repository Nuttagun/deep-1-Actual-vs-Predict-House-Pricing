# Step 1 : Prepare Dataset & Data Exploration

# เตรียมข้อมูล และ การสำรวจข้อมูล ก่อนเริ่มเทรน

from google.colab import drive
drive.mount('/content/drive')

# เชื่อม google drive เข้ากับ Colab เพื่อการดึงข้อมูล มาใช้งาน

import pandas as pd
# ใช้สำหรับการจัดการข้อมูลในรูปแบบตาราง เช่น DataFrame ซึ่งช่วยให้การจัดการข้อมูลในรูปแบบตารางง่ายขึ้น ( การอ่านไฟล์, วิเคราะห์, และจัดการข้อมูล )

data = pd.read_csv('/content/drive/MyDrive/DeepWorkshop/1/Dataset/Housing.csv')
# อ่านข้อมูลจาก path ที่เขียนไว้เข้ามาในตัวแปล data

data.head()
# เรียกดูข้อมูลใน data โดยเรียกมาดู 5 บรรทัด ( Default )

# .shape เป็นคำสั่งใน pandas ที่ใช้เพื่อตรวจสอบ ขนาด ของข้อมูล ( DataFrame หรือ Array )
# ผลลัพธ์จะออกมาในรูปแบบของ tuple : ( rows , columns )

rows, columns = data.shape
# สร้างตัวแปล rows , columns มาเก็บค่าของ data.shape

print(f"The dataset has {rows} rows and {columns} columns.")
# แสดงข้อความบ่งบอก rows และ columns ให้ดูง่ายขึ้น

data.info()
# .info เป็นคำสั่งใน pandas ที่ใช้สำหรับตรวจสอบข้อมูลใน DataFrame เพื่อแสดงรายละเอียดสำคัญของข้อมูล
# default จะแสดง RangeIndex ( rows ) , Data columns ( columns ) , จำนวนค่าที่ไม่ใช่ค่าว่าง (Non-Null Count) , ประเภทข้อมูล (Data Types) , หน่วยความจำที่ใช้ (Memory Usage)

data['price'] = data['price'] / 100
# column price จะถูกหาร 1000 เพื่อให้ตัวเลขมีค่าไม่เยอะเกินไป

data.describe()
# .describe() เป็นคำสั่งใน pandas ที่ใช้สำหรับแสดงสถิติพื้นฐานของข้อมูลใน DataFrame โดยค่าที่ได้จะช่วยให้เราเข้าใจข้อมูลเชิงตัวเลขในภาพรวม ( ค่าเฉลี่ย , ค่ามากที่สุด , ค่าน้อยที่สุด )

data.isnull().sum()
# .isnull() เป็นคำสั่งใน pandas ใช้ตรวจสอบแต่ละค่าภายใน DataFrame ว่าเป็นค่าว่างหรือไม่ และจะส่งผลลัพธ์ออกมาเป็น DataFrame ที่มีค่า True : สำหรับค่าที่ว่าง ( 1 ) และ False : สำหรับค่าที่ไม่ว่าง ( 0 )
# .sum() ใช้รวมค่า True ในแต่ละคอลัมน์ (เพราะ True ถูกนับเป็น 1 และ False เป็น 0) ซึ่งจะทำให้ได้จำนวนของค่าที่ว่างในแต่ละคอลัมน์

# Step 2 : Data Preprocessing

การเตรียมข้อมูลก่อนการวิเคราะห์

# Convert categorical features to numerical
data['mainroad'] = data['mainroad'].apply(lambda x: 1 if x == 'yes' else 0)
data['guestroom'] = data['guestroom'].apply(lambda x: 1 if x == 'yes' else 0)
data['basement'] = data['basement'].apply(lambda x: 1 if x == 'yes' else 0)
data['hotwaterheating'] = data['hotwaterheating'].apply(lambda x: 1 if x == 'yes' else 0)
data['airconditioning'] = data['airconditioning'].apply(lambda x: 1 if x == 'yes' else 0)
data['prefarea'] = data['prefarea'].apply(lambda x: 1 if x == 'yes' else 0)

# ใช้ .apply เพื่อทำงานกับข้อมูลในแต่ละแถวของคอลัมน์นั้น ๆ
# ใช้ lambda เพื่อกำหนดเงื่อนไข ให้เป็น 1 ถ้าใน column มีค่าเป็น yes และ เป็น 0 เมื่อไม่เข้าเงื่อนไข


# Convert furnishingstatus to dummy variables
data = pd.get_dummies(data, columns=['furnishingstatus'], drop_first=False)
# .get_dummies เป็นการสร้าง dummy variables ( column ) ขึ้นมาใหม่ตาม ค่าของ columns ที่กำหนด ex furnishingsatatus มีค่าใน column 2 ค่า : full , semi ก็จะสร้าง column ขึ้นมาใหม่ 2 column
# drop_first=False : คำสั่งนี้ระบุว่าจะเก็บ dummy variables สำหรับทุกค่าในคอลัมน์ furnishingstatus ไว้ทั้งหมด

data.head()
# เรียกดูข้อมูลใน data โดยเรียกมาดู 5 บรรทัด ( Default )

data.dtypes
# .dtypes เป็นคำสั่งใน pandas ที่ใช้เพื่อดู ประเภทของข้อมูล (data types) ของแต่ละคอลัมน์ใน DataFrame

data = data.astype(int)
# .astype เป็นการแปลงประเภทข้อมูลในแต่ละ column ให้เป็น type ที่เรากำหนด
data.head()
# เรียกดูข้อมูลใน data โดยเรียกมาดู 5 บรรทัด ( Default )

data.dtypes
# .dtypes เป็นคำสั่งใน pandas ที่ใช้เพื่อดู ประเภทของข้อมูล (data types) ของแต่ละคอลัมน์ใน DataFrame

Attributes = ['area', 'bedrooms', 'bathrooms', 'stories', 'mainroad', 'guestroom', 'basement', 'hotwaterheating', 'airconditioning', 'parking', 'prefarea', 'furnishingstatus_furnished', 'furnishingstatus_semi-furnished']
# เก็บชื่อ column แต่ละประเภทไว้ใน ตัวแปล Attributes

Score = []
# สร้างตัวแปล Score เพื่อใช้ในการเก็บค่าผลลัพท์ที่่ได้

# Step : 3 ) Split the Data into Training , Testing Sets , Train the Linear Regression Model , Make Predictions and Evaluate the Model

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score, mean_squared_error, mean_absolute_error,mean_absolute_percentage_error
from sklearn.inspection import permutation_importance
import numpy as np
import matplotlib.pyplot as plt

#นำเข้า Library ต่างๆ ของ sklearn [ model , linear , metrics , inspection ] , numpy , matplotlib

# กำหนด y เป็น 'price'
y = data['price']

# วนลูปเพื่อฝึกโมเดลกับ Attributes ทีละตัว
for attribute in Attributes:
    # ใช้ Attribute ทีละตัวในการฝึกโมเดล
    X = data[[attribute]]  # ใส่เป็น list เพื่อให้ X เป็น DataFrame (ยังคงเป็น 2 มิติแม้มีคอลัมน์เดียว)

    # แบ่งข้อมูลออกเป็นชุดฝึกและชุดทดสอบ
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # สร้างและฝึกโมเดล
    model = LinearRegression()
    model.fit(X_train, y_train)

    # ใช้โมเดลในการทำนาย
    y_pred = model.predict(X_test)

    # คำนวณค่า Mean Squared Error (MSE)
    mse = mean_squared_error(y_test, y_pred)

    # คำนวณค่า Mean Absolute Error (MAE)
    mae = mean_absolute_error(y_test, y_pred)

    # คำนวณค่า Mean Absolute Percentage Error (MAPE)
    mape = mean_absolute_percentage_error(y_test, y_pred)

    # คำนวณค่า Root Mean Squared Error (RMSE)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))

    # คำนวณค่า R-squared
    r2 = r2_score(y_test, y_pred)

    Score = pd.DataFrame([{
    'Attribute': attribute,
    'MSE': mse,
    'MAE': mae,
    'MAPE': mape,
    'RMSE': rmse,
    'R-squared': r2,
    'y_test': y_test,
    'y_pred': y_pred
}])

    #สร้าง DataFrame ชื่อ Score โดยใช้ข้อมูลที่รวมกันในรูปแบบของ dictionary โดยมีรายละเอียดของแต่ละคีย์ (key)



# Extract y_test from Score
y_test = Score['y_test'].iloc[0]
y_pred = Score['y_pred'].iloc[0]

# Plot
plt.scatter(y_test, y_pred, color='blue')
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], color='red', linewidth=2)
plt.xlabel("Actual Prices")
plt.ylabel("Predicted Prices")
plt.title("Actual vs Predicted Housing Prices")
plt.show()

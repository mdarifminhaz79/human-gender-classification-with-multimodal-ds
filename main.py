# app.py

import streamlit as st
import os
import numpy as np
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import Conv2D, MaxPool2D, Flatten, Dense, Dropout, BatchNormalization
from tensorflow.keras.utils import to_categorical
from sklearn.preprocessing import LabelEncoder
from PIL import Image
import pickle
from tqdm import tqdm

# -------------------------------
# 1️⃣ Optionally: Prepare & Train Model
# -------------------------------

TRAIN_MODEL = False  # Set True only if you want to train; else False to just load

if TRAIN_MODEL:
    # Example: paths
    train_path = 'UTKFace'
    test_path = 'crop_part1'

    train_img_path = os.listdir(train_path)[:2000]
    test_img_path = os.listdir(test_path)[:1000]
    ext = ('.bmp', '.gif', '.jpeg', '.jpg', '.png')

    # Function to import images
    def import_image(main_path, path):
        images = []
        for filename in tqdm(path):
            full_path = os.path.join(main_path, filename)
            img = Image.open(full_path).resize((120,120))
            img_arr = np.array(img)
            if img_arr.shape[-1] == 4:
                img_arr = img_arr[..., :3]
            images.append(img_arr)
        return np.array(images)/255.0

    train_image_arr = import_image(train_path, train_img_path)
    test_image_arr = import_image(test_path, test_img_path)

    # Extract age and gender
    train_age = [int(x.split('_')[0]) for x in train_img_path]
    test_age = [int(x.split('_')[0]) for x in test_img_path]

    train_gender = [int(x.split('_')[1]) for x in train_img_path]
    test_gender = [int(x.split('_')[1]) for x in test_img_path]

    # Function to combine age and gender into categories
    def label_person(age, gender):
        if age < 13:
            age_group = "baby"
            gender_text = "male" if gender==0 else "female"
            return f"{gender_text} baby"
        elif age < 30:
            gender_text = "man" if gender==0 else "woman"
            return f"young {gender_text}"
        elif age < 60:
            gender_text = "man" if gender==0 else "woman"
            return f"adult {gender_text}"
        else:
            gender_text = "man" if gender==0 else "woman"
            return f"old {gender_text}"

    train_labels = [label_person(a,g) for a,g in zip(train_age, train_gender)]
    test_labels = [label_person(a,g) for a,g in zip(test_age, test_gender)]

    # Encode labels
    encode = LabelEncoder()
    train_label = encode.fit_transform(train_labels)
    test_label = encode.transform(test_labels)
    num_classes = len(encode.classes_)

    # Save LabelEncoder
    with open("label_encoder.pkl","wb") as f:
        pickle.dump(encode, f)

    # Build CNN
    model = Sequential()
    model.add(Conv2D(32,(3,3),activation='relu',input_shape=(120,120,3)))
    model.add(BatchNormalization())
    model.add(MaxPool2D((3,3),strides=2))

    model.add(Conv2D(64,(3,3),activation='relu'))
    model.add(BatchNormalization())
    model.add(MaxPool2D((3,3),strides=2))

    model.add(Conv2D(128,(3,3),activation='relu'))
    model.add(BatchNormalization())
    model.add(MaxPool2D((3,3),strides=2))

    model.add(Flatten())
    model.add(Dense(128,activation='relu'))
    model.add(Dropout(0.2))
    model.add(Dense(128,activation='relu'))
    model.add(Dropout(0.2))
    model.add(Dense(num_classes,activation='softmax'))

    model.compile(loss='sparse_categorical_crossentropy',optimizer='adam',metrics=['accuracy'])

    # Train model
    model.fit(train_image_arr, train_label, validation_data=(test_image_arr,test_label), epochs=5, batch_size=32)

    # Save model
    model.save("human_age_gender_model.h5")

else:
    # -------------------------------
    # 2️⃣ Load model and label encoder
    # -------------------------------
    model = load_model("human_age_gender_model.h5")
    with open("label_encoder.pkl","rb") as f:
        encode = pickle.load(f)

# -------------------------------
# 3️⃣ Streamlit Interface
# -------------------------------
st.title("Human Age & Gender Classifier")
st.write("Upload a face image to predict age group and gender.")

uploaded_file = st.file_uploader("Choose an image...", type=["jpg","jpeg","png","bmp","gif"])

def preprocess_image(img):
    img = img.resize((120,120))
    img_arr = np.array(img)/255.0
    if img_arr.shape[-1] == 4:
        img_arr = img_arr[...,:3]
    img_arr = np.expand_dims(img_arr, axis=0)
    return img_arr

if uploaded_file is not None:
    img = Image.open(uploaded_file)
    st.image(img, caption="Uploaded Image", use_column_width=True)
    
    st.write("Predicting...")
    processed_img = preprocess_image(img)
    pred = model.predict(processed_img)
    class_idx = np.argmax(pred, axis=1)[0]
    class_name = encode.inverse_transform([class_idx])[0]
    
    st.success(f"Predicted: {class_name}")

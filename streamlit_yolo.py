import streamlit as st
from ultralytics import YOLO
import numpy as np
from PIL import Image
import cv2
st.title('Real time object detection')
col1, col2 = st.columns(2)
model = YOLO('yolov8n.pt')
with col1:
    uploaded_img = st.file_uploader('choose an image', type= ['jpg','png'])
    if uploaded_img is not None:
        img = np.array(Image.open(uploaded_img), dtype= np.uint8)
        results = model.predict(img, imgsz = 640, save = False, conf = 0.25, device = 'cpu')
        for result in results:
            boxes = result.boxes.xyxy
            class_ids = result.boxes.cls
            scores = result.boxes.conf
            for box, score, class_id in zip(boxes,scores,class_ids):
                x1,y1,x2,y2 = map(int,box)
                label = model.names[int(class_id)]
                confidence = float(score)
                cv2.rectangle(img, (x1,y1),(x2,y2),(0,225,0), 2)
                cv2. putText(img, f'{label}{confidence:.2f}', (x1,y1-10), cv2.FONT_HERSHEY_COMPLEX,0.5,(0,225,0), 2)
        st.image(img)
with col2:
    if "camera" not in st.session_state:
        st.session_state.camera = None
    FRAME_WINDOW = st.empty()
    button = st.checkbox("Real Time video")
    if button == True:
            if st.session_state.camera is None:
                st.session_state.camera = cv2.VideoCapture(0)
            while True:
                ret,frame = st.session_state.camera.read()
                if not ret:
                    st.write('failed to capture frame.')
                    break
                frame = cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)
                frame = cv2.flip(frame, 1)
                results = model.predict(frame,imgsz = 640,stream= True,conf = 0.5, device = 'cpu')
                for result in results:
                    boxes = result.boxes.xyxy
                    cls_id = result.boxes.cls
                    scores = result.boxes.conf
                    for box,score, class_id in zip(boxes,scores,cls_id):
                        x1,y1,x2,y2 = map(int,box)
                        label = model.names[int(class_id)]
                        confidence = float(score)
                        cv2.rectangle(frame, (x1,y1),(x2,y2), (0,225,0),2)
                        cv2.putText(frame, f'{label}{confidence:.2f}',(x1,y1-10), cv2.FONT_HERSHEY_COMPLEX, 0.5, (0,225,0), 2)
                FRAME_WINDOW.image(frame)
    else:
        if st.session_state.camera is not None:
            st.session_state.camera.release()
            st.session_state.camera = None
            FRAME_WINDOW.empty()
            st.success("Camera stopped ✅") 
            






    
from contextlib import asynccontextmanager
from ultralytics import YOLO
from fastapi import FastAPI, UploadFile, HTTPException
from io import BytesIO
from PIL import Image, UnidentifiedImageError
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
import os
import shutil
import tempfile
import cv2


ml_models = {}



@asynccontextmanager
async def lifespan(app: FastAPI):
    
    
    model = YOLO('../models/best.pt')
    ml_models["yolo_model"] = model
    yield

    ml_models.clear()


app = FastAPI(lifespan=lifespan)







app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)



def process_video(path: str, stride: int):
    model = ml_models["yolo_model"]
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        cap.release()
        return None

    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    frames = []
    idx = 0

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if idx % stride == 0:
                results = model(frame, verbose=False)[0]
                detections = [{
                    "class_id": int(box.cls),
                    "class_name": model.names[int(box.cls)],
                    "confidence": float(box.conf),
                    "bbox_xyxy": [float(v) for v in box.xyxy[0]],
                } for box in results.boxes]
                frames.append({"frame": idx, "detections": detections})
            idx += 1
    finally :
        cap.release()

    return {
        "fps": fps,
        "width": width,
        "height": height,
        "stride": stride,
        "frames": frames,
    }


@app.post("/predict_video")
async def predict_video(file: UploadFile, stride : int = 2):
    if stride < 1:
        raise HTTPException(status_code=400, detail='stride must be >= 1')

    with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tmp:
        shutil.copyfileobj(file.file, tmp)
        path = tmp.name

    try:
        result = await run_in_threadpool(process_video, path, stride)
    finally:
        os.remove(path)

    if result is None:
        raise HTTPException(status_code=400, detail="Could not read video file")
    return result

    

@app.post("/predict")
async def predict(file: UploadFile):

    image_bytes = await file.read()
    try:
        image = Image.open(BytesIO(image_bytes)).convert("RGB")
    except UnidentifiedImageError:
        raise HTTPException(status_code=400, detail="Invalid image file")

    model = ml_models["yolo_model"]


    results = (await run_in_threadpool(model, image))[0]


    detections = [{
        'class_id' : int(box.cls),
        'class_name' : model.names[int(box.cls)],
        'confidence' : float(box.conf),
        "bbox_xyxy": [float(v) for v in box.xyxy[0]],
    }
    
    for box in results.boxes
    ]
    


    
    return {"detections": detections}
#libraries
import streamlit as st
import json
import numpy as np
import librosa
import torch
import torch.nn as nn
from model import EmotionNet

#Title
st.title("Speech Emotion Recognition System")
st.write("Upload a short voice clip and the model will guess your emotion")



#predicting
SR = 16000
labels = json.load(open("label_classes.json"))
DURATION = 3
N_SAMPLES = SR * DURATION

#define pipeline

def pipeline(upload):


# loading the clip

    def load_clip(upload):
        audio, _ = librosa.load(upload, sr = SR) #setting the sample rate to 16000 Hz stored in SR variable
        audio, _ = librosa.effects.trim(audio, top_db = 25) #cutting scilence from the audio; anything more than 25 decibels quiter than the loudest part counts as silence


        if len(audio) > N_SAMPLES:
            audio = audio[:N_SAMPLES]
        else:
            audio = np.pad(audio, (0, N_SAMPLES - len(audio)))


        peak = np.max(np.abs(audio))
        if peak > 0:
            audio = audio/peak
        return audio
    audio = load_clip(upload)

# Defining the MFCC machine

    def get_mfcc(audio):
      mfcc = librosa.feature.mfcc(
          y = audio,
          sr = SR,
          n_mfcc = 40,
          n_fft = 400,
          hop_length = 160
      )
      delta = librosa.feature.delta(mfcc)
      features = np.vstack([mfcc, delta])

      return features

    data = get_mfcc(audio)

    #Scaling using the z score method using this formula : z = (x − μ) ÷ σ

    mean = np.load("mfcc_mean_3.npy")
    std = np.load("mfcc_std_3.npy")

    scaled_data = (data - mean) / (std + 1e-8)

    #Wrapping the code in a pytorch dataloader

    data = torch.tensor(scaled_data, dtype=torch.float32)

    return data

#Loading the model
@st.cache_resource
def load_model():
    model = EmotionNet()
    model.load_state_dict(torch.load("emotion_model_v3.pt", map_location="cpu"))
    model.eval()
    return model


#Uploading the file
tab_upload, tab_record = st.tabs(["Upload", "Record"])

with tab_upload:
    upload = st.file_uploader("Choose a .wav file", type=["wav"])
with tab_record:
    recording = st.audio_input("Record a short clip")

upload = upload if upload is not None else recording

if upload is not None:
    st.audio(upload)
    preprocessed_data = pipeline(upload)
    print(preprocessed_data.shape)
    
    model = load_model()
    
    with torch.no_grad():
        scores = model(preprocessed_data)

    probs = torch.softmax(scores, dim=1)[0]
    
    pred = probs.argmax().item()

    st.success(f"Predicted emotion: {labels[pred]}")
    st.write(f"Confidence: {probs[pred].item():.0%}")
    st.bar_chart(dict(zip(labels, probs.tolist())))



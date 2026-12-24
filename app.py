#libraries
import streamlit as st
import json
import numpy as np
import librosa
import torch

#Title
st.title("Speech Emotion Recognition System")
st.write("Upload a short voice clip and the model will guess your emotion")

#Uploading the file

upload = st.file_uploader("choose a .wav file", type = ["wav"])
if upload is not None:
    st.audio(upload)
else:
  print("upload an audio")


#predicting
SR = 16000
labels = json.load(open("label_classes.json"))
DURATION = 3
N_SAMPLES = SR * DURATION


'''
loading the clip
'''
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


'''
Defining the MFCC machine
'''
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

